"""Generate the MiniMax H3 Toybox T4 Colab notebooks."""

ENGINE_REF = 'master-1171-f93d45b'
ENGINE_SHA = 'f93d45bb33bccf15ccfd8df63202b63431c7dc83'

# Each item contains the CLI option, Hugging Face repo, revision, file, and byte count.
IMAGE_MODELS = [
    ('--diffusion-model', 'AtomicChat/MiniMax-H3-Image-GGUF',
     '5da8538f0b9a7a8a0afd1ff6ed22ade4b0134094',
     'MiniMax-H3-Image-AD-Q2_K.gguf', 7567053024),
    ('--llm', 'PrunaAI/P-Image-OSS-Comfy',
     '177745a635feb2f0adf3db3693297cb63fea3dda',
     'text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors', 5120870504),
    ('--vae', 'Comfy-Org/MiniMax-H3-Image',
     'a70325ac34ca5c0c83df578bb5e02237460c1d8d',
     'vae/minimax_h3_image_vae_fp16.safetensors', 1168505312),
]
VIDEO_MODELS = [
    ('--diffusion-model', 'OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion',
     '8c7524855fce361ace889d80141945aa0e096465',
     'Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors',
     12628159000),
    ('--llm', 'unsloth/MiniMax-H3-GGUF', 'babc040eff0084465460ead58fdb8ec44296f8dd',
     'qwen3vl_32b_minimax_h3-Q2_K_M.gguf', 13102161024),
    ('--vae', 'Comfy-Org/MiniMax-H3', '4b53a35191437de05370da548e59aeabe2a5a09a',
     'vae/minimax_h3_video_vae_fp16.safetensors', 5207808496),
    ('--audio-vae', 'Comfy-Org/MiniMax-H3', '4b53a35191437de05370da548e59aeabe2a5a09a',
     'vae/minimax_h3_audio_vae_fp32.safetensors', 605254808),
]

SETUP = '''import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

base = Path('/content/h3_t4')
base.mkdir(parents=True, exist_ok=True)
models_dir = base / PROFILE / 'models'
install_log = base / f'install-{PROFILE}.log'


def run_install_step(label, command, *, cwd=None):
    started = time.monotonic()
    last_output = ''
    print(f'▶ {label}', flush=True)
    with install_log.open('ab') as log, install_log.open('rb') as reader:
        log.write(f'\\n--- {label} ---\\n'.encode('utf-8'))
        log.flush()
        step_start = reader.seek(0, os.SEEK_END)
        process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                try:
                    returncode = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = int(time.monotonic() - started)
                    print(f'  {label}仍在進行，已等候 {elapsed} 秒', flush=True)
                    reader.seek(max(step_start, install_log.stat().st_size - 4000))
                    recent = '\\n'.join(reader.read().decode('utf-8', 'replace').strip().splitlines()[-4:])
                    if recent and recent != last_output:
                        print(recent, flush=True)
                        last_output = recent
        except KeyboardInterrupt:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            print(f'⏸ 已中斷：{label}', flush=True)
            raise
        if returncode:
            reader.seek(max(step_start, install_log.stat().st_size - 4000))
            tail = reader.read().decode('utf-8', 'replace').strip()
            raise RuntimeError(f'{label}失敗（代碼 {returncode}）。紀錄位於 {install_log}\\n{tail}')
    print(f'✓ {label}完成（{time.monotonic() - started:.0f} 秒）', flush=True)


def clone_if_needed(target, repo, ref, required_file, label):
    if (target / '.git').is_dir() and (target / required_file).is_file():
        return
    # Install to a temporary directory so a stopped download never looks like a usable checkout.
    with tempfile.TemporaryDirectory(prefix='.checkout-', dir=base) as tmp:
        staged = Path(tmp) / 'repo'
        run_install_step(label, ['git', 'clone', '--depth', '1', '--branch', ref, repo, str(staged)])
        if not (staged / required_file).is_file():
            raise RuntimeError(f'{label}缺少 {required_file}。')
        if target.exists():
            target.rename(target.with_name(f'{target.name}.interrupted-{time.time_ns()}'))
        staged.rename(target)

def prepare_gpu():
    no_gpu = 'Colab 沒有分配 NVIDIA GPU。可開啟 Toybox 查看作品，生成時請重新連到 T4 GPU。'
    if not shutil.which('nvidia-smi'):
        return None, no_gpu
    probe = subprocess.run(
        ['nvidia-smi', '-i', '0', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15,
    )
    gpu_info = probe.stdout.strip().split(',')
    if probe.returncode or len(gpu_info) != 3:
        return None, no_gpu
    gpu, capability, vram = (part.strip() for part in gpu_info)
    arch = capability.replace('.', '')
    if not arch.isdecimal() or int(arch) < 75:
        return None, f'{gpu} 的 Compute Capability 為 {capability}，需要 7.5 或更新。'
    print(f'{gpu} | Compute Capability {capability} | {vram}', flush=True)
    if PROFILE == 'video' and (not shutil.which('ffmpeg') or not shutil.which('ffprobe')):
        raise RuntimeError('找不到 FFmpeg 或 ffprobe。請使用 Colab 的標準 GPU 執行階段。')

    source = base / 'stable-diffusion.cpp'
    build = source / f'build-cuda-{arch}'
    sd_cli = build / 'bin' / 'sd-cli'
    clone_if_needed(source, 'https://github.com/leejet/stable-diffusion.cpp.git', ENGINE_REF,
                    'CMakeLists.txt', '下載推論引擎原始碼')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True, timeout=15).strip()
    if revision != ENGINE_SHA:
        raise RuntimeError(f'推論引擎版本不符。需要 {ENGINE_SHA}，目前是 {revision}。')
    if not sd_cli.is_file():
        nvcc = shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
        if not Path(nvcc).is_file() or not shutil.which('cmake'):
            raise RuntimeError('找不到 CUDA 編譯器或 CMake。請使用 Colab 的標準 T4 GPU 執行階段。')
        run_install_step(
            '下載 GGML 子模組',
            ['git', 'submodule', 'update', '--init', '--depth', '1', '--recursive', 'ggml'],
            cwd=source,
        )
        run_install_step(
            '設定 CUDA 編譯',
            ['cmake', '-S', str(source), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
             f'-DCMAKE_CUDA_COMPILER={nvcc}', f'-DCMAKE_CUDA_ARCHITECTURES={arch}',
             '-DSD_CUDA=ON', '-DSD_CUDA_CUTLASS_PATH:PATH=', '-DSD_USE_UPSTREAM_GGML=OFF',
             '-DSD_BUILD_EXAMPLES=ON'],
        )
        run_install_step(
            '編譯 sd-cli（首次執行較久）',
            ['cmake', '--build', str(build), '--target', 'sd-cli', '--parallel', '2'],
        )
    else:
        print('沿用已編譯的 sd-cli。', flush=True)

    print('▶ 檢查推論引擎的 CUDA 裝置', flush=True)
    sd_devices = subprocess.check_output([str(sd_cli), '--list-devices'], text=True, timeout=30)
    if 'cuda0' not in sd_devices.lower():
        raise RuntimeError(f'推論引擎沒有偵測到 CUDA 裝置。\\n{sd_devices}')
    print(sd_devices.strip())
    return sd_cli, ""

sd_cli = None
gpu_note = '推論引擎尚未就緒，請查看第 ① 格的紀錄。'
checkout = base / 'minimax-h3-colab'
app = checkout / 'toybox'
try:
    clone_if_needed(checkout, 'https://github.com/chengfengguo727-cmd/minimax-h3-colab.git', 'main',
                    'toybox/t4_runner.py', '下載 H3 Toybox')
    run_install_step(
        '檢查 Python 套件',
        [sys.executable, '-m', 'pip', 'install', '-q', 'av', 'pillow', 'huggingface_hub>=0.34,<2'],
    )
    sd_cli, gpu_note = prepare_gpu()
except KeyboardInterrupt:
    gpu_note = '第 ① 格已中斷。在同一個執行階段重跑 ① 就能沿用已完成的下載與編譯。'
if gpu_note:
    print(gpu_note)
else:
    print('✓ 推論引擎已就緒，可以執行第 ② 格。')
print(f'安裝紀錄：{install_log}')
'''

DOWNLOAD = '''def download_models():
    if sd_cli is None:
        print(gpu_note)
        return
    from google.colab import userdata
    from huggingface_hub import hf_hub_download

    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        hf_token = userdata.get('HF_TOKEN')
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        hf_token = None

    missing_bytes = sum(size for _, _, _, filename, size in WEIGHTS
                        if not (models_dir / filename).is_file() or (models_dir / filename).stat().st_size != size)
    if shutil.disk_usage(models_dir).free < missing_bytes:
        raise RuntimeError(f'Colab 磁碟空間不足，待下載的模型共 {missing_bytes / 1e9:.1f} GB。')

    for _, repo, revision, filename, size in WEIGHTS:
        target = models_dir / filename
        if target.is_file() and target.stat().st_size == size:
            print(f'沿用 {target.name}', flush=True)
            continue
        print(f'下載 {target.name}（{size / 1e9:.2f} GB）', flush=True)
        target = Path(hf_hub_download(
            repo_id=repo, filename=filename, revision=revision, local_dir=models_dir,
            force_download=target.is_file(), token=hf_token,
        ))
        if target.stat().st_size != size:
            raise RuntimeError(f'模型檔大小不符。請重跑此格重新下載 {target.name}。')
    print('模型檔已就緒。')

download_models()
'''

TOYBOX = '''#@title ③ 啟動 H3 Toybox
USE_DRIVE = False #@param {type:"boolean"}

import json
import os
import time
from urllib.error import URLError
from urllib.request import urlopen
from google.colab import output

data = base / PROFILE / 'toybox-data'
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    data = Path('/content/drive/MyDrive/H3Toybox_T4') / PROFILE
data.mkdir(parents=True, exist_ok=True)
settings_path = base / PROFILE / 'settings.json'
settings_path.parent.mkdir(parents=True, exist_ok=True)
settings = {
    'profile': PROFILE, 'cli': str(sd_cli) if sd_cli else None, 'reason': gpu_note,
    'weights': [(flag, str(models_dir / filename), size) for flag, _, _, filename, size in WEIGHTS],
}
port = 8191 if PROFILE == 'image' else 8192
log_path = settings_path.parent / 'toybox.log'

if 'toybox_t4' not in globals() or toybox_t4.poll() is not None:
    settings_path.write_text(json.dumps(settings, ensure_ascii=False), encoding='utf-8')
    with log_path.open('w', encoding='utf-8') as log:
        toybox_t4 = subprocess.Popen(
            [sys.executable, '-u', 'server.py'], cwd=app,
            env=dict(os.environ, H3TOYBOX_PORT=str(port),
                     H3TOYBOX_DATA=str(data), H3TOYBOX_T4_SETTINGS=str(settings_path)),
            stdout=log, stderr=subprocess.STDOUT,
        )
elif toybox_t4_settings != (data, settings):
    raise RuntimeError('Toybox 正在執行。切換儲存位置或引擎時請先完成工作，再重新連線。')
toybox_t4_settings = (data, settings)

ui_status = None
for _ in range(25):
    if toybox_t4.poll() is not None:
        break
    try:
        with urlopen(f'http://127.0.0.1:{port}/api/config', timeout=2) as response:
            ui_status = json.load(response)['t4']
        break
    except (URLError, TimeoutError):
        time.sleep(1)
if toybox_t4.poll() is not None or ui_status is None:
    raise RuntimeError(f'Toybox 尚未啟動。請查看 {log_path}\\n'
                       + log_path.read_text(encoding='utf-8', errors='replace')[-2500:])
if ui_status['profile'] != PROFILE:
    raise RuntimeError('連到不同的 Toybox。請檢查是否已啟動其他筆記本。')
print(f'📁 作品存放位置：{data}')
if not ui_status['ready']:
    print(ui_status['detail'])
output.serve_kernel_port_as_window(port, anchor_text='🧸 打開 H3 Toybox（T4）')
'''

DIAGNOSTICS = '''#@title 🔍 查看安裝與 Toybox 紀錄
from pathlib import Path
import os

for path in [Path('/content/h3_t4/install-{profile}.log'), Path('/content/h3_t4/{profile}/toybox.log')]:
    print(path)
    if path.is_file():
        with path.open('rb') as log:
            log.seek(max(0, path.stat().st_size - 12000), os.SEEK_SET)
            print(log.read().decode('utf-8', 'replace').strip())
    else:
        print('尚未產生紀錄。')
'''

USAGE = '''
在 Colab 選「執行階段 → 變更執行階段類型 → **T4 GPU**」。執行 ① 安裝、② 下載模型、③ 啟動 Toybox。按「🧸 打開 H3 Toybox（T4）」後，在網頁輸入提示詞並生成。

- Colab 若顯示「無法指派後端」，代表尚未分到 GPU。可先連線至 CPU，執行 ①、③ 開啟介面與作品紀錄。生成要重新連線到 GPU。
- 第 ① 格首次會編譯 CUDA 引擎，會定期顯示進度。若中斷，在同一個執行階段重跑 ①，已完成的編譯會沿用。可用最下方的「🔍 查看安裝與 Toybox 紀錄」找出失敗的階段。
- Toybox 的作品卡可預覽、下載、加入素材庫與載入設定。③ 可勾選 USE_DRIVE，把作品和素材庫存到 Google 雲端硬碟。
- 模型存於 Colab 本機磁碟並按需載入。下載遇到限流時，可在左側「密鑰」加入唯讀 HF_TOKEN 和筆記本存取權，再重跑 ②。

此頁是 T4 純文字生成實驗版。請用詳細的提示詞並先試預設解析度。
'''

IMAGE_INTRO = '''# H3 Toybox｜T4 文生圖

下載 AtomicChat **MiniMax-H3-Image AD-Q2_K GGUF**、有 H3 連接器的 **P-H3-Image 4B INT8** 文字編碼器和 H3-Image 專用 FP16 VAE，合計約 **13.9 GB**。預設以 6 步生成 1024×1024 PNG。顯存不足時可先試 768×768。

[圖像權重](https://huggingface.co/AtomicChat/MiniMax-H3-Image-GGUF) · [載入說明](https://github.com/leejet/stable-diffusion.cpp/blob/f93d45bb33bccf15ccfd8df63202b63431c7dc83/docs/models/minimax_h3_image.md)
'''
VIDEO_INTRO = '''# H3 Toybox｜T4 文生影片

影片模型固定使用 OliviaRossi **Sulphur3-10ErosMax-SingularityV2-TriPrism-TurboFusion Realism Pruned W4A8 Mixed**。該檔約 **12.6 GB**。加上 H3 Q2_K_M 文字編碼器、影片 VAE 和音訊 VAE，合計約 **31.5 GB**。

首次使用建議選 384×224、22 幀（24 FPS，約 0.9 秒）。取樣採模型作者建議的 8 步 Euler、影片 shift 12，推論引擎把音訊 shift 映射為 3。輸出為含原生 H3 音訊的 MP4。

[指定影片模型](https://huggingface.co/OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion) · [W4A8 載入說明](https://github.com/leejet/stable-diffusion.cpp/blob/f93d45bb33bccf15ccfd8df63202b63431c7dc83/docs/guides/int8_convrot.md#packed-int4-convrot)
'''


def build_t4_notebooks(md, code):
    notebooks = {}
    for profile, title, model_files, intro in [
        ('image', 'Image', IMAGE_MODELS, IMAGE_INTRO),
        ('video', 'Video', VIDEO_MODELS, VIDEO_INTRO),
    ]:
        model_list = '[\n' + ''.join(f'    {item!r},\n' for item in model_files) + ']'
        notebooks[f'H3_T4_Text_to_{title}.ipynb'] = [
            md(intro + USAGE),
            code('#@title ① 安裝 H3 Toybox 並檢查 GPU\n'
                 f'PROFILE = {profile!r}\nENGINE_REF = {ENGINE_REF!r}\nENGINE_SHA = {ENGINE_SHA!r}\n'
                 f'WEIGHTS = {model_list}\n\n' + SETUP),
            code('#@title ② 下載此筆記本的模型\n' + DOWNLOAD),
            code(TOYBOX),
            code(DIAGNOSTICS.format(profile=profile)),
        ]
    return notebooks
