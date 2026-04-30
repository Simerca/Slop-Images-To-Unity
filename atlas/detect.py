"""Detect individual sprites in a cutout RGBA image.

Three strategies are available:

  - "components"  : connected-component labelling on the alpha core.
                    Fast, robust when sprites have visible gaps.
  - "watershed"   : distance-transform peaks → watershed.
                    Splits sprites that touch pixel-to-pixel (game tiles,
                    composite scenes) using a `separation_distance` ≈ the
                    expected sprite half-size.
  - "grid"        : fixed-size grid slicing.
                    For uniform tilemaps where every cell is a sprite,
                    even when cells share borders.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


ImageInput = Union[str, Path, Image.Image]
Method = Literal["components", "watershed", "grid"]


@dataclass
class Sprite:
    name: str
    image: Image.Image     # RGBA crop, native size
    width: int
    height: int
    source_x: int
    source_y: int


def detect_sprites(
    cutout: ImageInput,
    *,
    method: Method = "components",
    core_alpha_threshold: int = 80,
    shadow_padding: int = 6,
    min_area: int = 400,
    closing_iterations: int = 2,
    # watershed-only
    separation_distance: int = 24,
    # grid-only
    grid_size: Optional[Tuple[int, int]] = None,
    grid_origin: Tuple[int, int] = (0, 0),
    name_prefix: str = "sprite",
) -> List[Sprite]:
    img = _load(cutout)
    arr = np.asarray(img)
    alpha = arr[..., 3]
    H, W = alpha.shape

    if method == "grid":
        if grid_size is None:
            raise ValueError("method='grid' requires grid_size=(w, h)")
        sprites = _detect_grid(img, alpha, grid_size, grid_origin, min_area)
    else:
        core = alpha > core_alpha_threshold
        if closing_iterations > 0:
            core = ndimage.binary_closing(core, iterations=closing_iterations)

        if method == "watershed":
            labeled = _watershed_separate(core, separation_distance)
        else:
            labeled, _ = ndimage.label(core)

        sprites = _bboxes_from_labels(img, labeled, shadow_padding, min_area)

    return _name_and_sort(sprites, name_prefix, H)


# ---------------------------------------------------------------------------
# strategy: connected components (default) — handled inline above
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# strategy: watershed
# ---------------------------------------------------------------------------

def _watershed_separate(mask: np.ndarray, separation_distance: int) -> np.ndarray:
    """Split touching components using distance-transform peaks as markers."""
    distance = ndimage.distance_transform_edt(mask)
    coords = peak_local_max(
        distance,
        min_distance=max(1, separation_distance),
        threshold_abs=max(1.0, separation_distance * 0.4),
        labels=mask.astype(np.int32),
    )
    if coords.size == 0:
        labeled, _ = ndimage.label(mask)
        return labeled

    markers = np.zeros(distance.shape, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    return watershed(-distance, markers, mask=mask)


# ---------------------------------------------------------------------------
# strategy: fixed grid
# ---------------------------------------------------------------------------

def _detect_grid(
    img: Image.Image,
    alpha: np.ndarray,
    grid_size: Tuple[int, int],
    origin: Tuple[int, int],
    min_area: int,
) -> List[Sprite]:
    cell_w, cell_h = grid_size
    ox, oy = origin
    H, W = alpha.shape

    sprites: List[Sprite] = []
    y = oy
    while y + cell_h <= H:
        x = ox
        while x + cell_w <= W:
            cell_alpha = alpha[y:y + cell_h, x:x + cell_w]
            if int((cell_alpha > 0).sum()) >= min_area:
                crop = img.crop((x, y, x + cell_w, y + cell_h))
                sprites.append(Sprite(
                    name="",
                    image=crop,
                    width=cell_w,
                    height=cell_h,
                    source_x=x,
                    source_y=y,
                ))
            x += cell_w
        y += cell_h

    return sprites


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def _bboxes_from_labels(
    img: Image.Image,
    labeled: np.ndarray,
    shadow_padding: int,
    min_area: int,
) -> List[Sprite]:
    H, W = labeled.shape
    sprites: List[Sprite] = []

    # ndimage.find_objects is much faster than np.where loops on big images
    slices = ndimage.find_objects(labeled)
    for lid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys = sl[0]
        xs = sl[1]
        # area = number of pixels in this label
        area = int((labeled[sl] == lid).sum())
        if area < min_area:
            continue
        y0 = max(0, ys.start - shadow_padding)
        x0 = max(0, xs.start - shadow_padding)
        y1 = min(H, ys.stop + shadow_padding)
        x1 = min(W, xs.stop + shadow_padding)

        crop = img.crop((x0, y0, x1, y1))
        sprites.append(Sprite(
            name="",
            image=crop,
            width=x1 - x0,
            height=y1 - y0,
            source_x=x0,
            source_y=y0,
        ))
    return sprites


def _name_and_sort(sprites: List[Sprite], name_prefix: str, height: int) -> List[Sprite]:
    row_buckets = max(8, height // 32)
    sprites.sort(key=lambda s: (s.source_y // row_buckets, s.source_x))
    for i, s in enumerate(sprites):
        s.name = f"{name_prefix}_{i:04d}"
    return sprites


def _load(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    return Image.open(image).convert("RGBA")
