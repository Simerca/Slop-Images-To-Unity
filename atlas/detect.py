"""Detect individual sprites in a cutout RGBA image via connected components.

We work on a high-alpha "core" mask so that faint drop-shadow pixels do not
bridge neighboring objects into one big blob. After labeling, each component's
bounding box is expanded by `shadow_padding` to recapture the soft shadow.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import numpy as np
from PIL import Image
from scipy import ndimage


ImageInput = Union[str, Path, Image.Image]


@dataclass
class Sprite:
    name: str
    image: Image.Image     # RGBA crop, native size (no resize)
    width: int
    height: int
    source_x: int          # top-left in the source cutout
    source_y: int


def detect_sprites(
    cutout: ImageInput,
    *,
    core_alpha_threshold: int = 80,
    shadow_padding: int = 6,
    min_area: int = 400,
    closing_iterations: int = 2,
    name_prefix: str = "sprite",
) -> List[Sprite]:
    img = _load(cutout)
    arr = np.asarray(img)
    alpha = arr[..., 3]
    H, W = alpha.shape

    core = alpha > core_alpha_threshold
    if closing_iterations > 0:
        # Fill thin gaps inside the object (text strokes, anti-aliased edges)
        core = ndimage.binary_closing(core, iterations=closing_iterations)

    labeled, n = ndimage.label(core)

    sprites: List[Sprite] = []
    for lid in range(1, n + 1):
        ys, xs = np.where(labeled == lid)
        if ys.size < min_area:
            continue
        y0 = max(0, int(ys.min()) - shadow_padding)
        x0 = max(0, int(xs.min()) - shadow_padding)
        y1 = min(H, int(ys.max()) + 1 + shadow_padding)
        x1 = min(W, int(xs.max()) + 1 + shadow_padding)

        crop = img.crop((x0, y0, x1, y1))
        sprites.append(Sprite(
            name="",
            image=crop,
            width=x1 - x0,
            height=y1 - y0,
            source_x=x0,
            source_y=y0,
        ))

    # Stable reading order: top-to-bottom rows, left-to-right within row
    row_buckets = max(8, H // 32)
    sprites.sort(key=lambda s: (s.source_y // row_buckets, s.source_x))

    for i, s in enumerate(sprites):
        s.name = f"{name_prefix}_{i:04d}"

    return sprites


def _load(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    return Image.open(image).convert("RGBA")
