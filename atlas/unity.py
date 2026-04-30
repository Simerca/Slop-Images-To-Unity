"""Atlas serialization in TexturePacker JSON Hash format.

Why this format:
  - It's the de-facto standard for atlas metadata.
  - Unity ingests it natively via the free `TexturePacker Importer` package
    (also handled by Unity's 2D Sprite Atlas with a small bridge script).
  - Pivot is reported per-sprite so client code can override per-asset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from .pack import Atlas


def write_atlas(
    atlas: Atlas,
    out_dir: str | Path,
    *,
    name: str = "atlas",
    pivot: tuple[float, float] = (0.5, 0.5),
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    png_path = out_dir / f"{name}.png"
    json_path = out_dir / f"{name}.json"

    atlas.image.save(png_path, format="PNG", optimize=True)

    frames = {}
    for p in atlas.placements:
        s = p.sprite
        frames[s.name] = {
            "frame": {"x": p.x, "y": p.y, "w": s.width, "h": s.height},
            "rotated": False,
            "trimmed": False,
            "spriteSourceSize": {"x": 0, "y": 0, "w": s.width, "h": s.height},
            "sourceSize": {"w": s.width, "h": s.height},
            "pivot": {"x": pivot[0], "y": pivot[1]},
            "sourceRect": {"x": s.source_x, "y": s.source_y, "w": s.width, "h": s.height},
        }

    payload = {
        "frames": frames,
        "meta": {
            "app": "AssetsMaker",
            "version": "1.0",
            "image": f"{name}.png",
            "format": "RGBA8888",
            "size": {"w": atlas.width, "h": atlas.height},
            "scale": "1",
        },
    }
    json_path.write_text(json.dumps(payload, indent=2))

    return {"png": png_path, "json": json_path}
