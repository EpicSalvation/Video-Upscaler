from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.archs.srvgg_arch import SRVGGNetCompact

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------

def detect_device() -> str:
    """Return the best available device string."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def should_use_fp16(device: str) -> bool:
    """Decide whether FP16 is safe for the given device."""
    return device == "cuda"


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, dict] = {
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "scale": 4,
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        ),
    },
    "RealESRGAN_x4plus_anime_6B": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "scale": 4,
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=6, num_grow_ch=32, scale=4,
        ),
    },
    "RealESRNet_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        "scale": 4,
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        ),
    },
    "RealESRGAN_x2plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "scale": 2,
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=2,
        ),
    },
    "realesr-general-x4v3": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "scale": 4,
        "build": lambda: SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_conv=32, upscale=4, act_type="prelu",
        ),
    },
}


def get_model_info(model_name: str) -> dict:
    """Return the registry entry for *model_name*, or raise."""
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY)
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available}"
        )
    return MODEL_REGISTRY[model_name]


# ---------------------------------------------------------------------------
# Preset loader
# ---------------------------------------------------------------------------

PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"


def load_preset(name_or_path: str) -> dict:
    """Load a TOML preset by name (from bundled presets/) or file path.

    Returns the contents of the ``[settings]`` table as a plain dict.
    """
    path = Path(name_or_path)
    if not path.suffix:
        # Treat as a bundled preset name
        path = PRESETS_DIR / f"{name_or_path}.toml"

    if not path.is_file():
        raise FileNotFoundError(f"Preset not found: {path}")

    with open(path, "rb") as f:
        data = tomllib.load(f)

    return data.get("settings", {})


# ---------------------------------------------------------------------------
# FFmpeg helpers
# ---------------------------------------------------------------------------

def extract_frames(
    video_path: Path,
    output_dir: Path,
    frame_format: str = "png",
) -> None:
    """Extract all frames from *video_path* into *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(output_dir / f"frame_%08d.{frame_format}")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-qmin", "1", "-q:v", "1",
        pattern,
        "-hide_banner", "-loglevel", "error",
    ]
    subprocess.run(cmd, check=True)


def get_frame_rate(video_path: Path) -> str:
    """Return the frame rate of *video_path* as a string (e.g. '24000/1001')."""
    cmd = [
        "ffprobe",
        "-v", "0",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def has_audio(video_path: Path) -> bool:
    """Return True if *video_path* contains an audio stream."""
    cmd = [
        "ffprobe",
        "-v", "0",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return bool(result.stdout.strip())


def reassemble_video(
    frames_dir: Path,
    output_path: Path,
    frame_rate: str,
    *,
    frame_format: str = "png",
    codec: str = "libx264",
    crf: int = 18,
    ffmpeg_preset: str = "medium",
    pix_fmt: str = "yuv420p",
    audio_source: Path | None = None,
) -> None:
    """Reassemble upscaled frames into a video, optionally remuxing audio."""
    pattern = str(frames_dir / f"frame_%08d.{frame_format}")

    cmd = [
        "ffmpeg",
        "-framerate", frame_rate,
        "-i", pattern,
    ]

    if audio_source is not None:
        cmd += ["-i", str(audio_source), "-map", "0:v", "-map", "1:a", "-c:a", "copy"]

    cmd += [
        "-c:v", codec,
        "-crf", str(crf),
        "-preset", ffmpeg_preset,
        "-pix_fmt", pix_fmt,
        str(output_path),
        "-hide_banner", "-loglevel", "error", "-y",
    ]
    subprocess.run(cmd, check=True)
