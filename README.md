# Video-Upscaler

A Python video upscaler powered by [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), designed to be highly tunable for the best performance across a wide range of hardware — with sane defaults that work out of the box on most machines.

---

## Features

- Multiple Real-ESRGAN models (general, anime, 2x/4x scale)
- Tile-based processing for VRAM-limited GPUs
- FP16 half-precision inference (auto-enabled on CUDA)
- Optional GFPGAN face enhancement
- Audio preserved from source (no re-encode)
- Named preset system for common hardware profiles
- tqdm progress bars with ETA

---

## File Structure

```
Video-Upscaler/
├── upscale.py                    # CLI entry point
├── requirements.txt
├── presets/                      # Bundled hardware/content presets
│   ├── safe.toml                 # Tile 128, no FP16 — works everywhere
│   ├── balanced.toml             # Documents the defaults
│   ├── performance.toml          # No tiling, FP16 — high-end GPU
│   ├── apple.toml                # MPS device, no FP16
│   ├── cpu.toml                  # CPU-only, small tile
│   ├── anime.toml                # Anime model + settings
│   └── 4k-output.toml            # H.265, crf=16, veryslow
└── video_upscaler/
    ├── __init__.py
    ├── config.py                 # UpscalerConfig dataclass + all defaults
    ├── processor.py              # VideoProcessor — full pipeline
    └── utils.py                  # Device detection, model registry, preset loader
```

---

## Usage

```bash
# Basic 4x upscale (auto-detects GPU)
python upscale.py input.mp4

# Anime content
python upscale.py input.mp4 -m RealESRGAN_x4plus_anime_6B

# Use a preset
python upscale.py input.mp4 --preset apple
python upscale.py input.mp4 --preset cpu
python upscale.py input.mp4 --preset /path/to/my_custom.toml

# 2x upscale, high-quality H.265 output
python upscale.py input.mp4 -m RealESRGAN_x2plus -s 2 --codec libx265 --crf 16 --preset slow

# Face enhancement (portrait/people content)
python upscale.py input.mp4 --face-enhance

# Low VRAM (4 GB GPU)
python upscale.py input.mp4 --tile 256

# CPU-only machine
python upscale.py input.mp4 --device cpu --no-fp16 --tile 128 --workers 2
```

---

## Preset System

The `--preset` argument loads a named hardware or content profile, eliminating the need to dial in individual flags manually. CLI arguments always override preset values.

**Bundled presets:**

| Preset | Key settings | Best for |
|--------|-------------|----------|
| `safe` | `tile_size=128, fp16=false` | Any hardware — guaranteed to work |
| `balanced` | All defaults | Reference / documentation |
| `performance` | `tile_size=0, fp16=true` | High-end GPU (16+ GB VRAM) |
| `apple` | `device=mps, fp16=false, tile_size=512` | Apple Silicon (M1/M2/M3) |
| `cpu` | `device=cpu, fp16=false, tile_size=128, workers=2` | CPU-only machines |
| `anime` | `model_name=RealESRGAN_x4plus_anime_6B` | Anime / cartoon content |
| `4k-output` | `codec=libx265, crf=16, ffmpeg_preset=veryslow` | Maximum output quality |

Custom presets are plain TOML files:

```toml
# my_preset.toml
[settings]
device = "cuda"
tile_size = 256
fp16 = true
crf = 20
```

---

## Hardware Tuning Guide

| VRAM | Recommended flags |
|------|------------------|
| 4 GB | `--tile 256 --fp16` or `--preset safe` |
| 6–8 GB | defaults (no flags needed) |
| 12–16 GB | `--tile 0` |
| CPU only | `--preset cpu` |
| Apple Silicon | `--preset apple` |

---

## Tunable Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `-m` / `--model` | `RealESRGAN_x4plus` | Model to use |
| `-s` / `--scale` | `4` | Output scale factor (2 or 4) |
| `--tile` | `512` | Tile size in pixels; `0` disables tiling |
| `--tile-pad` | `10` | Tile overlap padding (prevents seams) |
| `--pre-pad` | `10` | Extra padding before processing |
| `--fp16` / `--no-fp16` | auto | FP16 half-precision (auto: on for CUDA) |
| `--device` | auto | `cuda`, `mps`, or `cpu` |
| `--gpu-id` | `None` | GPU index for multi-GPU systems |
| `--batch-size` | `1` | Frames per inference batch |
| `--workers` | `4` | CPU threads for frame I/O |
| `--face-enhance` | off | Apply GFPGAN face enhancement |
| `--denoise-strength` | `0.5` | Denoise blend (RealESRNet / realesr-general only) |
| `--frame-format` | `png` | Intermediate frame format (`png` or `jpg`) |
| `--codec` | `libx264` | Output video codec |
| `--crf` | `18` | Constant Rate Factor quality (lower = better) |
| `--preset` | `medium` | FFmpeg encoding speed/compression preset |
| `--pix-fmt` | `yuv420p` | Output pixel format |
| `--output-format` | `mp4` | Output container format |

### Supported Models

| Model | Scale | Speed | Best for |
|-------|-------|-------|---------|
| `RealESRGAN_x4plus` | 4x | Medium | General video (default) |
| `RealESRGAN_x4plus_anime_6B` | 4x | Fast | Anime / cartoon |
| `RealESRNet_x4plus` | 4x | Medium | General + denoise control |
| `RealESRGAN_x2plus` | 2x | Fast | Moderate upscaling |
| `realesr-general-x4v3` | 4x | Fastest | General, lightweight |

---

## Installation

> **Note:** Install PyTorch separately first with the correct CUDA version for your system from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
# Install PyTorch (example: CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

### Post-install fix

`basicsr` references `torchvision.transforms.functional_tensor`, which was removed in newer versions of torchvision. After installing, patch the import in your venv:

In `.venv/Lib/site-packages/basicsr/data/degradations.py`, replace:
```python
from torchvision.transforms.functional_tensor import rgb_to_grayscale
```
with:
```python
try:
    from torchvision.transforms.functional_tensor import rgb_to_grayscale
except ModuleNotFoundError:
    from torchvision.transforms.functional import rgb_to_grayscale
```

Model weights (~17–64 MB depending on model) are downloaded automatically on first run.

---

## Processing Pipeline

1. Extract frames to a temporary directory via ffmpeg
2. Load Real-ESRGAN model (weights auto-downloaded by basicsr)
3. Upscale frames with tiling and optional face enhancement
4. Reassemble video with ffmpeg — original audio is remuxed without re-encoding
5. Temp directory is cleaned up (always, even on error)

---

## Requirements

- Python 3.10–3.12 (3.13+ not supported due to basicsr compatibility)
- FFmpeg installed and on `PATH`
- NVIDIA GPU with CUDA recommended (CPU and Apple Silicon MPS also supported)
