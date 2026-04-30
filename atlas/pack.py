"""Group sprites by native size and lay them out in a logical grid.

Strategy:
  - Bucket sprites whose (w, h) fall within `size_tolerance` of a reference size.
  - Sort buckets from largest cell to smallest.
  - Each bucket → uniform-cell grid (cell = max(w) x max(h) inside the bucket).
  - Stack buckets vertically, pad between cells.
  - Pad atlas dims to the next power of 2 (Unity-friendly).

No resampling, no rotation, no trim — sizes are kept native.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from PIL import Image

from .detect import Sprite


@dataclass
class PlacedSprite:
    sprite: Sprite
    x: int
    y: int


@dataclass
class Atlas:
    image: Image.Image
    width: int
    height: int
    placements: List[PlacedSprite]


def pack_logical_grid(
    sprites: List[Sprite],
    *,
    padding: int = 2,
    max_width: int = 2048,
    size_tolerance: float = 0.10,
    pow2: bool = True,
) -> Atlas:
    if not sprites:
        return Atlas(
            image=Image.new("RGBA", (1, 1), (0, 0, 0, 0)),
            width=1, height=1, placements=[],
        )

    groups = _group_by_size(sprites, tolerance=size_tolerance)
    # biggest-cell groups first
    sorted_keys = sorted(groups.keys(), key=lambda k: -(k[0] * k[1]))

    placements: List[PlacedSprite] = []
    cursor_y = padding
    atlas_w = padding * 2

    for key in sorted_keys:
        group = groups[key]
        cell_w = max(s.width for s in group) + padding
        cell_h = max(s.height for s in group) + padding

        cols = max(1, (max_width - padding) // cell_w)
        rows = math.ceil(len(group) / cols)
        used_w = padding + cols * cell_w
        atlas_w = max(atlas_w, used_w)

        for i, s in enumerate(group):
            row, col = divmod(i, cols)
            placements.append(PlacedSprite(
                sprite=s,
                x=padding + col * cell_w,
                y=cursor_y + row * cell_h,
            ))

        cursor_y += rows * cell_h

    atlas_h = cursor_y + padding

    if pow2:
        atlas_w = 1 << max(1, atlas_w - 1).bit_length()
        atlas_h = 1 << max(1, atlas_h - 1).bit_length()

    canvas = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    for p in placements:
        canvas.paste(p.sprite.image, (p.x, p.y), p.sprite.image)

    return Atlas(image=canvas, width=atlas_w, height=atlas_h, placements=placements)


def _group_by_size(
    sprites: List[Sprite],
    *,
    tolerance: float,
) -> Dict[Tuple[int, int], List[Sprite]]:
    groups: Dict[Tuple[int, int], List[Sprite]] = {}
    for s in sprites:
        key = _canonical_key(s, groups.keys(), tolerance)
        groups.setdefault(key, []).append(s)
    return groups


def _canonical_key(
    s: Sprite,
    existing_keys,
    tolerance: float,
) -> Tuple[int, int]:
    """Return existing key if (w, h) is within tolerance; else create one."""
    sw, sh = s.width, s.height
    for kw, kh in existing_keys:
        tol_w = int(max(kw, sw) * tolerance) + 1
        tol_h = int(max(kh, sh) * tolerance) + 1
        if abs(kw - sw) <= tol_w and abs(kh - sh) <= tol_h:
            return (kw, kh)
    return (sw, sh)
