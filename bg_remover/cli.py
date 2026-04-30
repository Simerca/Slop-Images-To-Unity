"""CLI: python -m bg_remover.cli INPUT [-o OUTPUT] [--model ...] [--matting]"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .core import RemoveOptions, remove_background


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bg_remover",
        description="Remove image background with sharp edges and shadow preservation.",
    )
    p.add_argument("input", type=Path, help="Input image path")
    p.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output PNG path (default: <input>.cutout.png next to input)",
    )
    p.add_argument(
        "--model", default="birefnet-general",
        choices=[
            "birefnet-general", "birefnet-general-lite", "birefnet-portrait",
            "birefnet-dis", "birefnet-hrsod", "isnet-general-use", "u2net",
        ],
        help="Segmentation model (default: birefnet-general)",
    )
    p.add_argument(
        "--matting", action="store_true",
        help="Enable pymatting closed-form alpha refinement (slower, finer borders)",
    )
    p.add_argument(
        "--no-sharpen", action="store_true",
        help="Disable edge crispening",
    )
    p.add_argument(
        "--sharpen-strength", type=float, default=0.6,
        help="Edge sharpening strength 0..1.5 (default 0.6)",
    )
    p.add_argument(
        "--no-decontaminate", action="store_true",
        help="Disable foreground color estimation (decontamination)",
    )
    p.add_argument(
        "--detect-holes", action="store_true",
        help="Auto-detect bg color and chroma-key matching pixels everywhere "
             "(makes interior holes in sprite-sheet assets transparent)",
    )
    p.add_argument(
        "--bg-color", default=None,
        help="Override auto bg color, e.g. '255,255,255' (only used with --detect-holes)",
    )
    p.add_argument(
        "--bg-tolerance", type=float, default=18.0,
        help="RGB distance below which a pixel is considered bg (default 18)",
    )
    p.add_argument(
        "--bg-soft-range", type=float, default=22.0,
        help="Soft falloff width above tolerance (default 22)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2

    output = args.output or args.input.with_suffix(".cutout.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    bg_color = None
    if args.bg_color:
        try:
            r, g, b = (int(x.strip()) for x in args.bg_color.split(","))
            bg_color = (r, g, b)
        except Exception:
            print(f"error: --bg-color must be 'R,G,B' (got {args.bg_color!r})", file=sys.stderr)
            return 2

    opts = RemoveOptions(
        model=args.model,
        alpha_matting=args.matting,
        edge_sharpen=not args.no_sharpen,
        edge_sharpen_strength=args.sharpen_strength,
        decontaminate=not args.no_decontaminate,
        detect_holes=args.detect_holes,
        bg_color=bg_color,
        bg_color_tolerance=args.bg_tolerance,
        bg_color_soft_range=args.bg_soft_range,
    )

    t0 = time.perf_counter()
    result = remove_background(args.input, opts)
    elapsed = time.perf_counter() - t0

    result.save(output, format="PNG", optimize=True)
    print(f"ok  model={args.model}  matting={args.matting}  {elapsed:.2f}s  -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
