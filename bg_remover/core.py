"""
Background removal core.

Pipeline (in order):

  1. BiRefNet (SOTA dichotomous segmentation) → high-quality continuous alpha.
  2. rembg's `post_process_mask` is OFF (it's the usual halo / bavure source).
  3. Foreground color estimation (pymatting `estimate_foreground_ml`):
     reconstructs the true foreground RGB on partial-alpha pixels — eliminates
     the white / background-color halo that otherwise shows when compositing
     over a contrasting backdrop. This is what protects highlights.
  4. Optional interior hole detection: chroma-keys pixels inside the silhouette
     whose color matches the auto-detected background color, so closed-region
     "holes" in sprite-sheet assets become transparent.
  5. Optional edge crispening that fires only on STEEP alpha transitions,
     so genuine shadow gradients are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

from pymatting import estimate_foreground_ml
from rembg import new_session, remove


ModelName = Literal[
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "isnet-general-use",
    "u2net",
]

ImageInput = Union[str, Path, bytes, bytearray, Image.Image]
RGB = Tuple[int, int, int]


@dataclass
class RemoveOptions:
    model: ModelName = "birefnet-general"

    # pymatting closed-form alpha matting refinement (rembg-side, trimap from BiRefNet).
    # Off by default — BiRefNet's native alpha is already clean and matting can
    # over-soften hard product edges.
    alpha_matting: bool = False
    alpha_matting_foreground_threshold: int = 240
    alpha_matting_background_threshold: int = 15
    alpha_matting_erode_size: int = 5

    # Foreground color estimation (decontaminates partial-alpha pixels).
    # ON by default — this is what kills the halo when compositing on
    # arbitrary backgrounds, and what keeps real highlight pixels true to color.
    decontaminate: bool = True

    # Interior hole detection: pixels matching the bg color *inside* the silhouette
    # are made transparent (handles sprite-sheet assets with intentional holes).
    detect_holes: bool = False
    bg_color: Optional[RGB] = None              # if None, auto-detect from corners
    bg_color_tolerance: float = 18.0            # full transparent below this RGB distance
    bg_color_soft_range: float = 22.0           # soft falloff width above tolerance

    # Edge crispening. Only applied where the alpha gradient is steep,
    # so soft shadows / highlights stay intact.
    edge_sharpen: bool = True
    edge_sharpen_strength: float = 0.6
    edge_sharpen_radius: float = 1.0
    edge_gradient_threshold: float = 25.0


def remove_background(
    image: ImageInput,
    options: RemoveOptions | None = None,
) -> Image.Image:
    opts = options or RemoveOptions()
    src = _load(image)

    bg_color = opts.bg_color or (_detect_bg_color(src) if opts.detect_holes else None)

    session = new_session(opts.model)
    cut = remove(
        src,
        session=session,
        alpha_matting=opts.alpha_matting,
        alpha_matting_foreground_threshold=opts.alpha_matting_foreground_threshold,
        alpha_matting_background_threshold=opts.alpha_matting_background_threshold,
        alpha_matting_erode_size=opts.alpha_matting_erode_size,
        post_process_mask=False,
    ).convert("RGBA")

    if opts.decontaminate:
        cut = _decontaminate(cut)

    if opts.detect_holes and bg_color is not None:
        cut = _chroma_key_bg_color(
            cut,
            bg_color=bg_color,
            tolerance=opts.bg_color_tolerance,
            soft_range=opts.bg_color_soft_range,
        )

    if opts.edge_sharpen and opts.edge_sharpen_strength > 0:
        cut = _crispen_edges(
            cut,
            strength=opts.edge_sharpen_strength,
            radius=opts.edge_sharpen_radius,
            gradient_threshold=opts.edge_gradient_threshold,
        )

    return cut


def _load(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGBA")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(BytesIO(image)).convert("RGBA")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def _detect_bg_color(img: Image.Image) -> RGB:
    """Median color of the four image corners."""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    n = max(4, min(h, w) // 30)
    corners = np.concatenate([
        arr[:n, :n].reshape(-1, 3),
        arr[:n, -n:].reshape(-1, 3),
        arr[-n:, :n].reshape(-1, 3),
        arr[-n:, -n:].reshape(-1, 3),
    ])
    med = np.median(corners, axis=0).astype(int)
    return (int(med[0]), int(med[1]), int(med[2]))


def _decontaminate(rgba: Image.Image) -> Image.Image:
    """Replace partial-alpha RGB with the estimated true foreground color.

    Uses pymatting's ML foreground estimator. Pixels with alpha=0 or alpha=255
    are unchanged; only the soft-edge band is recolored. This eliminates the
    background-color halo that otherwise shows when compositing on a different
    backdrop, and keeps highlights / glows true to their original color.
    """
    arr = np.asarray(rgba).astype(np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    if not ((alpha > 0.001) & (alpha < 0.999)).any():
        return rgba  # nothing partial to decontaminate

    fg = estimate_foreground_ml(rgb, alpha)
    out = arr.copy()
    out[..., :3] = np.clip(fg, 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGBA")


def _chroma_key_bg_color(
    rgba: Image.Image,
    *,
    bg_color: RGB,
    tolerance: float,
    soft_range: float,
) -> Image.Image:
    """Reduce alpha for pixels matching the background color.

    A pixel whose RGB is within `tolerance` of `bg_color` becomes fully
    transparent; pixels between `tolerance` and `tolerance + soft_range` get a
    smooth falloff; anything farther is unchanged. This is what makes intended
    interior holes (e.g. a cut-out shape against a uniform sprite-sheet bg)
    transparent without harming the rest of the foreground.
    """
    arr = np.asarray(rgba).astype(np.float32)
    rgb = arr[..., :3]
    a = arr[..., 3]
    bg = np.array(bg_color, dtype=np.float32)

    dist = np.sqrt(((rgb - bg) ** 2).sum(axis=-1))
    factor = np.clip((dist - tolerance) / max(soft_range, 1e-6), 0.0, 1.0)

    new_a = (a * factor).astype(np.uint8)
    out = arr.astype(np.uint8).copy()
    out[..., 3] = new_a
    return Image.fromarray(out, mode="RGBA")


def _crispen_edges(
    rgba: Image.Image,
    *,
    strength: float,
    radius: float,
    gradient_threshold: float,
) -> Image.Image:
    """Sharpen alpha only where transitions are already steep.

    Steep transitions (real silhouette edges) get an unsharp boost.
    Gentle gradients (real soft shadows) are left untouched.
    """
    arr = np.asarray(rgba).astype(np.float32)
    alpha = arr[..., 3]

    blurred = np.asarray(
        Image.fromarray(alpha.astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=radius)
        ),
        dtype=np.float32,
    )

    gx = np.zeros_like(alpha)
    gy = np.zeros_like(alpha)
    gx[:, 1:-1] = alpha[:, 2:] - alpha[:, :-2]
    gy[1:-1, :] = alpha[2:, :] - alpha[:-2, :]
    grad_mag = np.sqrt(gx * gx + gy * gy)

    edge_mask = grad_mag > gradient_threshold

    sharpened = np.clip(alpha + strength * (alpha - blurred), 0.0, 255.0)
    out_alpha = np.where(edge_mask, sharpened, alpha).astype(np.uint8)

    out = arr.astype(np.uint8).copy()
    out[..., 3] = out_alpha
    return Image.fromarray(out, mode="RGBA")
