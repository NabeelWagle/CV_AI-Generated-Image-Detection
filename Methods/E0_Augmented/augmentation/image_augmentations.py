"""Deterministic PIL image corruptions; input images are never modified."""

from io import BytesIO
from math import isfinite

from PIL import Image, ImageFilter


_RESAMPLING = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


def _resampling(name):
    if not isinstance(name, str) or name not in _RESAMPLING:
        raise ValueError(f"Interpolation must be one of {tuple(_RESAMPLING)}")
    return _RESAMPLING[name]


def _dimensions(size):
    if isinstance(size, int) and not isinstance(size, bool):
        size = (size, size)
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in size)):
        raise ValueError("size must be a positive integer or (width, height) pair")
    return tuple(size)


def reduce_resolution(image, size=112, *, downsampling="bicubic",
                      upsampling="bicubic", restore_size=True):
    """Resize to size, optionally restore input dimensions with separate interpolation.

    An integer keeps the original square-target convention; use (width, height)
    for rectangular targets. Reject targets larger than the input on either axis
    so this operation actually represents resolution reduction.
    """
    target = _dimensions(size)
    down = _resampling(downsampling)
    up = _resampling(upsampling)
    if not isinstance(restore_size, bool):
        raise ValueError("restore_size must be a bool")
    if any(low > original for low, original in zip(target, image.size)):
        raise ValueError("Reduction target must not exceed input dimensions")
    low_res = image.resize(target, down)
    if not restore_size:
        return low_res
    with low_res:
        return low_res.resize(image.size, up)


def jpeg_compression(image, quality=65, *, subsampling=2):
    """In-memory JPEG round trip returning RGB; quality 1..95, subsampling 0/1/2.

    Subsampling 2 explicitly selects Pillow's usual 4:2:0 default. Fixing Pillow
    and its JPEG codec version is also necessary for byte-level reproducibility.
    """
    if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 95:
        raise ValueError("quality must be an integer from 1 to 95")
    if isinstance(subsampling, bool) or not isinstance(subsampling, int) or subsampling not in (0, 1, 2):
        raise ValueError("subsampling must be 0, 1 or 2")
    with BytesIO() as buffer:
        with image.convert("RGB") as rgb:
            rgb.save(buffer, format="JPEG", quality=quality, subsampling=subsampling,
                     optimize=False, progressive=False)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB").copy()


def gaussian_blur(image, sigma=3):
    """Apply Pillow GaussianBlur(radius=sigma); zero returns an unchanged copy."""
    if (isinstance(sigma, bool) or not isinstance(sigma, (int, float))
            or not isfinite(sigma) or sigma < 0):
        raise ValueError("sigma must be a finite non-negative number")
    return image.filter(ImageFilter.GaussianBlur(radius=sigma))
