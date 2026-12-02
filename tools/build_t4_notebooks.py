"""Generate the standalone MiniMax H3 T4 Colab notebooks."""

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

SETUP = '''import shutil
import subprocess
import sys
from pathlib import Path

if not shutil.which('nvidia-smi'):
    raise RuntimeError('請在「執行階段 → 變更執行階段類型」選 T4 GPU，再重新連線。')
gpu_probe = subprocess.run(
    ['nvidia-smi', '-i', '0', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader'],
    capture_output=True, text=True,
)
gpu_info = gpu_probe.stdout.strip().split(',')
if gpu_probe.returncode or len(gpu_info) != 3:
    raise RuntimeError('執行階段沒有可用的 NVIDIA GPU。請選 T4 GPU，再重新連線。')
gpu, capability, vram = (part.strip() for part in gpu_info)
arch = capability.replace('.', '')
if not arch.isdecimal() or int(arch) < 75:
    raise RuntimeError(f'{gpu} 的 Compute Capability 為 {capability}，需要 7.5 或更新。')
print(f'{gpu} | Compute Capability {capability} | {vram}', flush=True)

base = Path('/content/h3_t4')
source = base / 'stable-diffusion.cpp'
build = source / f'build-cuda-{arch}'
sd_cli = build / 'bin' / 'sd-cli'
if not (source / '.git').is_dir():
    base.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ['git', 'clone', '--depth', '1', '--branch', ENGINE_REF,
         'https://github.com/leejet/stable-diffusion.cpp.git', str(source)],
        check=True,
    )
revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
if revision != ENGINE_SHA:
    raise RuntimeError(f'推論引擎版本不符。需要 {ENGINE_SHA}，目前是 {revision}。')
if not sd_cli.is_file():
    nvcc = shutil.which('nvcc') or '/usr/local/cuda/bin/nvcc'
    if not Path(nvcc).is_file() or not shutil.which('cmake'):
        raise RuntimeError('找不到 CUDA 編譯器或 CMake。請使用 Colab 的標準 T4 GPU 執行階段。')
    subprocess.run(
        ['git', 'submodule', 'update', '--init', '--depth', '1', '--recursive', 'ggml'],
        cwd=source, check=True,
    )
    subprocess.run(
        ['cmake', '-S', str(source), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
         f'-DCMAKE_CUDA_COMPILER={nvcc}', f'-DCMAKE_CUDA_ARCHITECTURES={arch}',
         '-DSD_CUDA=ON', '-DSD_CUDA_CUTLASS_PATH:PATH=', '-DSD_USE_UPSTREAM_GGML=OFF',
         '-DSD_BUILD_EXAMPLES=ON'],
        check=True,
    )
    subprocess.run(
        ['cmake', '--build', str(build), '--target', 'sd-cli', '--parallel', '2'],
        check=True,
    )

sd_devices = subprocess.check_output([str(sd_cli), '--list-devices'], text=True)
if 'cuda0' not in sd_devices.lower():
    raise RuntimeError(f'推論引擎沒有偵測到 CUDA 裝置。\\n{sd_devices}')
print(sd_devices.strip())
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub>=0.34,<2'], check=True)
'''

FFMPEG_CHECK = '''
if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
    raise RuntimeError('找不到 FFmpeg 或 ffprobe。請使用 Colab 的標準 GPU 執行階段。')
'''

DOWNLOAD = '''from google.colab import userdata
from huggingface_hub import hf_hub_download

models_dir = base / PROFILE / 'models'
models_dir.mkdir(parents=True, exist_ok=True)
try:
    hf_token = userdata.get('HF_TOKEN')
except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
    hf_token = None

missing_bytes = 0
for _, _, _, filename, size in WEIGHTS:
    target = models_dir / filename
    if not target.is_file() or target.stat().st_size != size:
        missing_bytes += size
if shutil.disk_usage(models_dir).free < missing_bytes:
    raise RuntimeError(f'Colab 磁碟空間不足，待下載的模型共 {missing_bytes / 1e9:.1f} GB。')

model_args = []
for flag, repo, revision, filename, size in WEIGHTS:
    target = models_dir / filename
    if target.is_file() and target.stat().st_size == size:
        print(f'沿用 {target.name}', flush=True)
    else:
        print(f'下載 {target.name}（{size / 1e9:.2f} GB）', flush=True)
        target = Path(hf_hub_download(
            repo_id=repo, filename=filename, revision=revision, local_dir=models_dir,
            force_download=target.is_file(), token=hf_token,
        ))
        if target.stat().st_size != size:
            raise RuntimeError(f'模型檔大小不符。請重跑此格重新下載 {target.name}。')
    model_args.extend([flag, str(target)])
print('模型檔已就緒。')
'''

GENERATION = '''import random
from datetime import datetime
from IPython.display import DISPLAY_CLASS, display

if not prompt.strip():
    raise ValueError('請輸入提示詞。')
if seed < -1 or seed > 2**32 - 1:
    raise ValueError('seed 請填 -1 或 0 至 4294967295 的整數。')
actual_seed = random.getrandbits(32) if seed == -1 else seed
width, height = map(int, size.split('x'))
output_dir = base / PROFILE / 'output'
output_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
result = output_dir / f'h3_{PROFILE}_{stamp}.RESULT_EXT'
print(f'開始生成 {width}×{height}，種子 {actual_seed}', flush=True)
command = [
    str(sd_cli), *model_args, '--prompt', prompt.strip(), '--width', str(width),
    '--height', str(height), '--seed', str(actual_seed), '--rng', 'cpu',
    '--cfg-scale', '1.0', '--sampling-method', 'euler', '--vae-tiling', '--flash-attn', 'auto',
    '--backend', 'cuda0', '--params-backend', 'disk', '--mmap', '--max-vram', 'cuda0=12',
    '--output', str(result),
]
MODE_ARGS
subprocess.run(command, check=True)
if not result.is_file() or not result.stat().st_size:
    raise RuntimeError('生成程式已結束，但沒有輸出檔。請查看本格上方的推論紀錄。')
VERIFY_RESULT
print(f'已儲存 {result}', flush=True)
display(DISPLAY_CALL)
if download_result:
    from google.colab import files
    files.download(str(result))
'''

IMAGE_FORM = '''#@title ③ 輸入提示詞並生圖
prompt = "A silver tabby cat sitting by an open window, soft morning light from the left, film photography, finely detailed fur" #@param {type:"string"}
size = "1024x1024" #@param ["1024x1024", "1024x576", "576x1024", "768x768"]
seed = -1 #@param {type:"integer"}
download_result = False #@param {type:"boolean"}

'''
VIDEO_FORM = '''#@title ③ 輸入提示詞並生影片
prompt = "A red fox trots through a foggy pine forest. Low tracking shot. Soft wind and footsteps on damp leaves." #@param {type:"string"}
size = "384x224" #@param ["384x224", "224x384", "512x288", "288x512"]
frames = "22" #@param ["22", "39", "56"]
seed = -1 #@param {type:"integer"}
download_result = False #@param {type:"boolean"}

'''
VIDEO_ARGS = '''command.extend([
    '--mode', 'vid_gen', '--video-frames', frames, '--fps', '24', '--steps', '8',
    '--flow-shift', '12',
])'''
VIDEO_CHECK = '''import json

probe = json.loads(subprocess.check_output(
    ['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'json', str(result)],
    text=True,
))
stream_types = {stream['codec_type'] for stream in probe['streams']}
if not {'video', 'audio'} <= stream_types:
    raise RuntimeError(f'輸出缺少影片或音訊串流。檔案位於 {result}，請查看推論紀錄。')
'''

USAGE = '''
在 Colab 選「執行階段 → 變更執行階段類型 → **T4 GPU**」，依序執行 ① 至 ③。第一次會編譯 CUDA 推論引擎並下載模型。換提示詞時只需重跑 ③。

- 填寫詳細的英文提示詞。種子填 -1 會隨機選擇，填非負整數可重用同一個種子。
- 模型檔存在 Colab 本機磁碟，推論時會按需載入。表述的下載量是模型檔的大小，顯存還包含推論工作空間。
- 生成前勾選 download_result 可自動下載。成品也會在 Colab 左側「檔案」中出現。重設執行階段會清除本機檔案。
- Hugging Face 下載若遇到限流，可在 Colab 左側「密鑰」加入唯讀 HF_TOKEN 和筆記本存取權，再重跑 ②。

此頁是供 T4 使用的實驗版。提示詞、解析度和 Colab 可用記憶體都會影響生成時間。
'''

IMAGE_INTRO = '''# MiniMax H3-Image｜T4 文生圖

下載 AtomicChat **MiniMax-H3-Image AD-Q2_K GGUF**、有 H3 連接器的 **P-H3-Image 4B INT8** 文字編碼器和 H3-Image 專用 FP16 VAE，合計約 **13.9 GB**。預設以 6 步生成 1024×1024 PNG。顯存不足時可先試 768×768。

[圖像權重](https://huggingface.co/AtomicChat/MiniMax-H3-Image-GGUF) · [載入說明](https://github.com/leejet/stable-diffusion.cpp/blob/f93d45bb33bccf15ccfd8df63202b63431c7dc83/docs/models/minimax_h3_image.md)
'''
VIDEO_INTRO = '''# MiniMax H3 TriPrism TurboFusion｜T4 文生影片

影片模型固定使用 OliviaRossi **Sulphur3-10ErosMax-SingularityV2-TriPrism-TurboFusion Realism Pruned W4A8 Mixed**。該檔約 **12.6 GB**。加上 H3 Q2_K_M 文字編碼器、影片 VAE 和音訊 VAE，合計約 **31.5 GB**。

首次使用建議選 384×224、22 幀（24 FPS，約 0.9 秒）。取樣採模型作者建議的 8 步 Euler、影片 shift 12，推論引擎把音訊 shift 映射為 3。輸出為含原生 H3 音訊的 MP4。

[指定影片模型](https://huggingface.co/OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion) · [W4A8 載入說明](https://github.com/leejet/stable-diffusion.cpp/blob/f93d45bb33bccf15ccfd8df63202b63431c7dc83/docs/guides/int8_convrot.md#packed-int4-convrot)
'''


def build_t4_notebooks(md, code):
    notebooks = {}
    for profile, title, model_files, intro, form in [
        ('image', 'Image', IMAGE_MODELS, IMAGE_INTRO, IMAGE_FORM),
        ('video', 'Video', VIDEO_MODELS, VIDEO_INTRO, VIDEO_FORM),
    ]:
        is_video = profile == 'video'
        model_list = '[\n' + ''.join(f'    {item!r},\n' for item in model_files) + ']'
        generation = (
            GENERATION.replace('DISPLAY_CLASS', 'Video' if is_video else 'Image')
            .replace('RESULT_EXT', 'mp4' if is_video else 'png')
            .replace('MODE_ARGS', VIDEO_ARGS if is_video else
                     "command.extend(['--steps', '6', '--sigmas', 'minimax-h3-image'])")
            .replace('VERIFY_RESULT\n', VIDEO_CHECK if is_video else '')
            .replace('DISPLAY_CALL', 'Video(filename=str(result), embed=True)' if is_video else
                     'Image(filename=str(result))')
        )
        notebooks[f'H3_T4_Text_to_{title}.ipynb'] = [
            md(intro + USAGE),
            code('#@title ① 檢查 GPU 並編譯 CUDA 推論引擎\n'
                 f'ENGINE_REF = {ENGINE_REF!r}\nENGINE_SHA = {ENGINE_SHA!r}\n\n'
                 + SETUP + (FFMPEG_CHECK if is_video else '')),
            code('#@title ② 下載此筆記本的模型\n'
                 f'PROFILE = {profile!r}\nWEIGHTS = {model_list}\n\n' + DOWNLOAD),
            code(form + generation),
        ]
    return notebooks
