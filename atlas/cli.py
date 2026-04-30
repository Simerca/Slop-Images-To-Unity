"""CLI: python -m atlas.cli CUTOUT_PNG -o OUT_DIR"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .detect import detect_sprites
from .pack import pack_logical_grid
from .unity import write_atlas


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="atlas",
        description="Slice a cutout RGBA PNG into sprites and pack a "
                    "Unity-ready atlas (PNG + TexturePacker JSON).",
    )
    p.add_argument("input", type=Path, help="RGBA cutout PNG (output of bg_remover)")
    p.add_argument("-o", "--output", type=Path, default=Path("atlas_out"),
                   help="Output directory (default: atlas_out/)")
    p.add_argument("--name", default="atlas", help="Atlas base name")
    p.add_argument("--padding", type=int, default=2,
                   help="Pixels between sprites in the atlas (default 2)")
    p.add_argument("--max-width", type=int, default=2048,
                   help="Atlas max width before wrapping (default 2048)")
    p.add_argument("--no-pow2", action="store_true",
                   help="Disable padding atlas dimensions to next power of 2")
    p.add_argument("--method", default="components",
                   choices=["components", "watershed", "grid"],
                   help="Sprite isolation strategy (default: components)")
    p.add_argument("--separation-distance", type=int, default=24,
                   help="watershed: min distance between sprite centers, ~ "
                        "expected sprite half-size (default 24)")
    p.add_argument("--grid-size", default=None,
                   help="grid: cell size 'WxH' (e.g. '64x64')")
    p.add_argument("--grid-origin", default="0,0",
                   help="grid: origin offset 'X,Y' (default 0,0)")
    p.add_argument("--alpha-threshold", type=int, default=80,
                   help="Alpha threshold for sprite-core detection (default 80)")
    p.add_argument("--shadow-padding", type=int, default=6,
                   help="Pixels around each sprite bbox to keep drop shadows")
    p.add_argument("--min-area", type=int, default=400,
                   help="Drop blobs smaller than this many pixels (default 400)")
    p.add_argument("--size-tolerance", type=float, default=0.10,
                   help="Same-size grouping tolerance, fraction (default 0.10)")
    p.add_argument("--debug-overlay", action="store_true",
                   help="Also write <name>.debug.png with bboxes drawn")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.input.exists():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2

    grid_size = None
    grid_origin = (0, 0)
    if args.method == "grid":
        if not args.grid_size:
            print("error: --grid-size 'WxH' is required when --method grid", file=sys.stderr)
            return 2
        try:
            gw, gh = (int(v) for v in args.grid_size.lower().split("x"))
            grid_size = (gw, gh)
            ox, oy = (int(v) for v in args.grid_origin.split(","))
            grid_origin = (ox, oy)
        except Exception:
            print(f"error: invalid --grid-size or --grid-origin", file=sys.stderr)
            return 2

    t0 = time.perf_counter()
    sprites = detect_sprites(
        args.input,
        method=args.method,
        core_alpha_threshold=args.alpha_threshold,
        shadow_padding=args.shadow_padding,
        min_area=args.min_area,
        separation_distance=args.separation_distance,
        grid_size=grid_size,
        grid_origin=grid_origin,
    )
    t_detect = time.perf_counter() - t0

    if not sprites:
        print("error: no sprites detected; try lowering --min-area or --alpha-threshold",
              file=sys.stderr)
        return 1

    t1 = time.perf_counter()
    atlas = pack_logical_grid(
        sprites,
        padding=args.padding,
        max_width=args.max_width,
        size_tolerance=args.size_tolerance,
        pow2=not args.no_pow2,
    )
    t_pack = time.perf_counter() - t1

    paths = write_atlas(atlas, args.output, name=args.name)

    print(f"detected: {len(sprites)} sprites  ({t_detect:.2f}s)")
    print(f"packed:   {atlas.width}x{atlas.height}  ({t_pack:.2f}s)")
    print(f"png:      {paths['png']}")
    print(f"json:     {paths['json']}")

    if args.debug_overlay:
        _save_debug_overlay(args.input, sprites, args.output / f"{args.name}.debug.png")

    return 0


def _save_debug_overlay(input_path: Path, sprites, out_path: Path) -> None:
    from PIL import Image, ImageDraw
    base = Image.open(input_path).convert("RGBA")
    bg = Image.new("RGBA", base.size, (255, 0, 255, 255))
    composite = Image.alpha_composite(bg, base).convert("RGBA")
    draw = ImageDraw.Draw(composite)
    for s in sprites:
        x0, y0 = s.source_x, s.source_y
        x1, y1 = x0 + s.width, y0 + s.height
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 255, 0, 255), width=2)
    composite.convert("RGB").save(out_path)


if __name__ == "__main__":
    raise SystemExit(main())
