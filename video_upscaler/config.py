from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class UpscalerConfig:
    """All tunable parameters for the video upscaling pipeline."""

    # Model
    model_name: str = "RealESRGAN_x4plus"
    scale: int = 4
    denoise_strength: float = 0.5

    # Tiling / inference
    tile_size: int = 512
    tile_pad: int = 10
    pre_pad: int = 10
    fp16: bool | None = None  # None = auto-detect
    batch_size: int = 1

    # Device
    device: str | None = None  # None = auto-detect
    gpu_id: int | None = None

    # Processing
    workers: int = 4
    face_enhance: bool = False

    # Frame I/O
    frame_format: str = "png"

    # FFmpeg output
    codec: str = "libx264"
    crf: int = 18
    ffmpeg_preset: str = "medium"
    pix_fmt: str = "yuv420p"
    output_format: str = "mp4"

    # Output path (None = auto-generated from input)
    output: str | None = None

    def merge(self, overrides: dict) -> None:
        """Apply a dict of overrides (e.g. from a preset) to this config.

        Only keys that correspond to existing fields are applied.
        ``None`` values in *overrides* are skipped so that CLI defaults
        don't clobber preset values.
        """
        for key, value in overrides.items():
            if value is not None and hasattr(self, key):
                setattr(self, key, value)
