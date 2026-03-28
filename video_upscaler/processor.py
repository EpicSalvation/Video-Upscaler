from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from realesrgan import RealESRGANer
from tqdm import tqdm

from video_upscaler.config import UpscalerConfig
from video_upscaler.utils import (
    detect_device,
    extract_frames,
    get_frame_rate,
    get_model_info,
    has_audio,
    reassemble_video,
    should_use_fp16,
)


class VideoProcessor:
    """End-to-end video upscaling pipeline."""

    def __init__(self, config: UpscalerConfig) -> None:
        self.config = config
        self._resolve_auto_settings()
        self._upsampler: RealESRGANer | None = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _resolve_auto_settings(self) -> None:
        """Fill in auto-detected values for device and fp16."""
        cfg = self.config
        if cfg.device is None:
            cfg.device = detect_device()
        if cfg.fp16 is None:
            cfg.fp16 = should_use_fp16(cfg.device)

    def _build_upsampler(self) -> RealESRGANer:
        """Construct the RealESRGANer instance from current config."""
        cfg = self.config
        info = get_model_info(cfg.model_name)
        model = info["build"]()

        kwargs: dict = dict(
            scale=info["scale"],
            model_path=info["url"],
            model=model,
            tile=cfg.tile_size,
            tile_pad=cfg.tile_pad,
            pre_pad=cfg.pre_pad,
            half=cfg.fp16,
            device=cfg.device,
        )
        if cfg.gpu_id is not None:
            kwargs["gpu_id"] = cfg.gpu_id

        # denoise_strength only applies to RealESRNet / realesr-general models
        if cfg.model_name in ("RealESRNet_x4plus", "realesr-general-x4v3"):
            kwargs["dni_weight"] = [cfg.denoise_strength, 1 - cfg.denoise_strength]

        upsampler = RealESRGANer(**kwargs)

        if cfg.face_enhance:
            from gfpgan import GFPGANer

            self._face_enhancer = GFPGANer(
                model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
                upscale=info["scale"],
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=upsampler,
            )

        return upsampler

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def process(self, input_path: str | Path) -> Path:
        """Run the full upscale pipeline and return the output file path."""
        input_path = Path(input_path).resolve()
        if not input_path.is_file():
            raise FileNotFoundError(f"Input video not found: {input_path}")

        cfg = self.config
        output_path = self._resolve_output_path(input_path)

        # Create the upsampler
        print(f"Loading model: {cfg.model_name} (device={cfg.device}, fp16={cfg.fp16})")
        self._upsampler = self._build_upsampler()

        tmp_dir = Path(tempfile.mkdtemp(prefix="vupscale_"))
        raw_frames = tmp_dir / "raw"
        upscaled_frames = tmp_dir / "upscaled"
        upscaled_frames.mkdir()

        try:
            # Step 1: Extract frames
            print("Extracting frames…")
            extract_frames(input_path, raw_frames, cfg.frame_format)
            frame_files = sorted(raw_frames.glob(f"*.{cfg.frame_format}"))
            if not frame_files:
                raise RuntimeError("No frames extracted — is the input a valid video?")
            print(f"  {len(frame_files)} frames extracted")

            # Step 2: Get frame rate
            frame_rate = get_frame_rate(input_path)

            # Step 3: Upscale frames
            print("Upscaling frames…")
            self._upscale_frames(frame_files, upscaled_frames)

            # Step 4: Reassemble video
            print("Reassembling video…")
            audio_source = input_path if has_audio(input_path) else None
            reassemble_video(
                upscaled_frames,
                output_path,
                frame_rate,
                frame_format=cfg.frame_format,
                codec=cfg.codec,
                crf=cfg.crf,
                ffmpeg_preset=cfg.ffmpeg_preset,
                pix_fmt=cfg.pix_fmt,
                audio_source=audio_source,
            )

            print(f"Done → {output_path}")
            return output_path

        finally:
            # Step 5: Cleanup
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _upscale_frames(
        self, frame_files: list[Path], output_dir: Path
    ) -> None:
        """Upscale each frame and write to *output_dir*."""
        cfg = self.config
        assert self._upsampler is not None

        for frame_path in tqdm(frame_files, desc="Upscaling", unit="frame"):
            img = cv2.imread(str(frame_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"Failed to read frame: {frame_path}")

            if cfg.face_enhance:
                _, _, output = self._face_enhancer.enhance(
                    img, has_aligned=False, only_center_face=False, paste_back=True
                )
            else:
                output, _ = self._upsampler.enhance(img, outscale=cfg.scale)

            out_path = output_dir / frame_path.name
            cv2.imwrite(str(out_path), output)

    def _resolve_output_path(self, input_path: Path) -> Path:
        """Determine the output file path."""
        cfg = self.config
        if cfg.output:
            return Path(cfg.output).resolve()

        stem = input_path.stem
        suffix = f".{cfg.output_format}"
        return input_path.with_name(f"{stem}_{cfg.scale}x{suffix}")
