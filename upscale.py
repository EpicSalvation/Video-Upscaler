#!/usr/bin/env python3
"""CLI entry point for the video upscaler."""
from __future__ import annotations

import argparse
import sys

from video_upscaler.config import UpscalerConfig
from video_upscaler.processor import VideoProcessor
from video_upscaler.utils import load_preset, MODEL_REGISTRY


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Upscale video using Real-ESRGAN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument("input", help="Input video file")
    p.add_argument("-o", "--output", default=None, help="Output file path (default: <input>_<scale>x.<format>)")

    # Model
    p.add_argument(
        "-m", "--model",
        default=None,
        choices=list(MODEL_REGISTRY),
        help="Real-ESRGAN model (default: RealESRGAN_x4plus)",
    )
    p.add_argument("-s", "--scale", type=int, default=None, help="Output scale factor (default: 4)")
    p.add_argument("--denoise-strength", type=float, default=None, help="Denoise strength 0-1 (default: 0.5)")

    # Tiling / inference
    p.add_argument("--tile", type=int, default=None, help="Tile size in px; 0 disables (default: 512)")
    p.add_argument("--tile-pad", type=int, default=None, help="Tile overlap padding (default: 10)")
    p.add_argument("--pre-pad", type=int, default=None, help="Pre-processing padding (default: 10)")
    p.add_argument("--batch-size", type=int, default=None, help="Frames per batch (default: 1)")

    # FP16
    fp16_group = p.add_mutually_exclusive_group()
    fp16_group.add_argument("--fp16", action="store_true", default=None, help="Force FP16 half-precision")
    fp16_group.add_argument("--no-fp16", action="store_true", default=False, help="Disable FP16")

    # Device
    p.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"], help="Compute device (default: auto)")
    p.add_argument("--gpu-id", type=int, default=None, help="GPU index for multi-GPU")

    # Processing
    p.add_argument("--workers", type=int, default=None, help="CPU threads for I/O (default: 4)")
    p.add_argument("--face-enhance", action="store_true", default=None, help="Enable GFPGAN face enhancement")

    # Frame I/O
    p.add_argument("--frame-format", default=None, choices=["png", "jpg"], help="Intermediate format (default: png)")

    # FFmpeg output
    p.add_argument("--codec", default=None, help="Output codec (default: libx264)")
    p.add_argument("--crf", type=int, default=None, help="CRF quality (default: 18)")
    p.add_argument("--preset", default=None, help="Bundled preset name or path to .toml file")
    p.add_argument("--ffmpeg-preset", default=None, help="FFmpeg speed preset (default: medium)")
    p.add_argument("--pix-fmt", default=None, help="Pixel format (default: yuv420p)")
    p.add_argument("--output-format", default=None, help="Container format (default: mp4)")

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Start with defaults
    config = UpscalerConfig()

    # Layer 1: Apply preset (if any)
    if args.preset:
        preset_values = load_preset(args.preset)
        config.merge(preset_values)

    # Layer 2: Apply CLI overrides
    cli_overrides: dict = {}

    if args.model is not None:
        cli_overrides["model_name"] = args.model
    if args.scale is not None:
        cli_overrides["scale"] = args.scale
    if args.denoise_strength is not None:
        cli_overrides["denoise_strength"] = args.denoise_strength
    if args.tile is not None:
        cli_overrides["tile_size"] = args.tile
    if args.tile_pad is not None:
        cli_overrides["tile_pad"] = args.tile_pad
    if args.pre_pad is not None:
        cli_overrides["pre_pad"] = args.pre_pad
    if args.batch_size is not None:
        cli_overrides["batch_size"] = args.batch_size
    if args.device is not None:
        cli_overrides["device"] = args.device
    if args.gpu_id is not None:
        cli_overrides["gpu_id"] = args.gpu_id
    if args.workers is not None:
        cli_overrides["workers"] = args.workers
    if args.face_enhance:
        cli_overrides["face_enhance"] = True
    if args.frame_format is not None:
        cli_overrides["frame_format"] = args.frame_format
    if args.codec is not None:
        cli_overrides["codec"] = args.codec
    if args.crf is not None:
        cli_overrides["crf"] = args.crf
    if args.ffmpeg_preset is not None:
        cli_overrides["ffmpeg_preset"] = args.ffmpeg_preset
    if args.pix_fmt is not None:
        cli_overrides["pix_fmt"] = args.pix_fmt
    if args.output_format is not None:
        cli_overrides["output_format"] = args.output_format
    if args.output is not None:
        cli_overrides["output"] = args.output

    # Handle fp16 / no-fp16
    if args.fp16:
        cli_overrides["fp16"] = True
    elif args.no_fp16:
        cli_overrides["fp16"] = False

    config.merge(cli_overrides)

    # Run pipeline
    processor = VideoProcessor(config)
    try:
        processor.process(args.input)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
