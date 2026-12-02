"""Run the single-purpose, low-memory Toybox profiles with sd-cli."""

import json
import queue
import random
import subprocess
import threading
import time
import uuid
from pathlib import Path


SIZES = {
    "image": ("1024x1024", "1024x576", "576x1024", "768x768"),
    "video": ("384x224", "224x384", "512x288", "288x512"),
}
FRAMES = (22, 39, 56)


class T4Runner:
    def __init__(self, settings, outputs, logs, save_job):
        self.profile = settings["profile"]
        self.sizes = SIZES[self.profile]
        self.cli = Path(settings["cli"]) if settings.get("cli") else None
        self.weights = settings["weights"]
        self.reason = settings.get("reason")
        self.outputs = outputs
        self.logs = logs
        self.save_job = save_job
        self.queue = queue.Queue()
        self.logs.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self.work, daemon=True).start()

    def status(self):
        detail = ""
        if self.reason or self.cli is None or not self.cli.is_file():
            detail = self.reason or "推論引擎尚未就緒，請執行筆記本第 ① 格。"
        else:
            for _, filename, size in self.weights:
                path = Path(filename)
                if not path.is_file() or path.stat().st_size != size:
                    detail = "模型尚未下載完成，請執行筆記本第 ② 格。"
                    break
        return {"profile": self.profile, "sizes": self.sizes,
                "frames": FRAMES if self.profile == "video" else (), "ready": not detail, "detail": detail}

    def submit(self, body):
        status = self.status()
        if not status["ready"]:
            raise RuntimeError(status["detail"])
        is_video = self.profile == "video"
        mode = "text" if is_video else "image"
        if body.get("mode") != mode or body.get("tray") or body.get("first_id") or body.get("last_id"):
            raise ValueError("這個 T4 筆記本只接受純文字生成。")
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("請輸入提示詞。")
        size = body.get("t4_size")
        if size not in self.sizes:
            raise ValueError("請選擇此 T4 版提供的解析度。")
        width, height = map(int, size.split("x"))
        seed = body.get("seed")
        if seed is None:
            seed = random.getrandbits(32)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed 須為 0 至 4294967295 的整數，或留空。")
        job = {"id": uuid.uuid4().hex[:12], "created": time.time(), "status": "queued", "mode": mode,
               "task": "T2VA" if is_video else "T2I", "prompt": prompt.strip(), "final_prompt": prompt.strip(),
               "width": width, "height": height, "seed": seed}
        if is_video:
            frames = body.get("t4_frames")
            if type(frames) is not int or frames not in FRAMES:
                raise ValueError("請選擇此 T4 版提供的幀數。")
            job.update(frames=frames, seconds=round(frames / 24, 2))
        self.save_job(job)
        queued = dict(job)
        self.queue.put(job)
        return queued

    def work(self):
        while True:
            job = self.queue.get()
            try:
                job.update(status="running", started=time.time())
                self.save_job(job)
                filename = self.render(job)
                media = "image" if self.profile == "image" else "video"
                job.update(status="done", finished=time.time(), **{media: {"filename": filename}})
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                job.update(status="error", finished=time.time(), error=str(exc))
            finally:
                try:
                    self.save_job(job)
                finally:
                    self.queue.task_done()

    def render(self, job):
        is_video = self.profile == "video"
        suffix = "mp4" if is_video else "png"
        result = self.outputs / f"h3_t4_{job['id']}.{suffix}"
        draft = result.with_stem(result.stem + ".partial")
        log = self.logs / f"{job['id']}.log"
        command = [str(self.cli)]
        for flag, path, _ in self.weights:
            command.extend([flag, path])
        command.extend([
            "--prompt", job["prompt"], "--width", str(job["width"]), "--height", str(job["height"]),
            "--seed", str(job["seed"]), "--rng", "cpu", "--cfg-scale", "1.0", "--sampling-method", "euler",
            "--vae-tiling", "--flash-attn", "auto", "--backend", "cuda0", "--params-backend", "disk",
            "--mmap", "--max-vram", "cuda0=12", "--output", str(draft),
        ])
        if is_video:
            command.extend(["--mode", "vid_gen", "--video-frames", str(job["frames"]), "--fps", "24",
                            "--steps", "8", "--flow-shift", "12"])
        else:
            command.extend(["--steps", "6", "--sigmas", "minimax-h3-image"])

        try:
            with log.open("wb") as out:
                run = subprocess.run(command, stdout=out, stderr=subprocess.STDOUT)
            if run.returncode or not draft.is_file() or not draft.stat().st_size:
                with log.open("rb") as out:
                    out.seek(max(0, log.stat().st_size - 2000))
                    tail = out.read().decode("utf-8", "replace").strip()
                raise RuntimeError(f"推論失敗（代碼 {run.returncode}）。{tail or '請查看推論紀錄。'}")
            if is_video:
                probe = subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(draft)],
                    text=True,
                )
                kinds = {stream.get("codec_type") for stream in json.loads(probe).get("streams", [])}
                if not {"video", "audio"} <= kinds:
                    raise RuntimeError("輸出的 MP4 缺少影片或音訊串流。")
            draft.replace(result)
            return result.name
        finally:
            draft.unlink(missing_ok=True)
