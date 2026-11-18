"""Streaming GenImage split adapter and deterministic test-time corruptions.

Each Source points directly to a directory containing ai/ and nature/.
Generator and split are explicit metadata, never guessed from parent names.
"""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import warnings

from PIL import Image, UnidentifiedImageError

from .image_augmentations import (
    _dimensions, _resampling, gaussian_blur, jpeg_compression, reduce_resolution,
)


SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})


def _component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("generator/split must be a safe, non-empty path component")
    return value


@dataclass(frozen=True)
class Source:
    generator: str
    split: str
    root: Path

    def __post_init__(self):
        _component(self.generator)
        _component(self.split)
        object.__setattr__(self, "root", Path(self.root).resolve())
        for label in ("ai", "nature"):
            directory = self.root / label
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError(f"Expected a real {label}/ directory under {self.root}")


@dataclass(frozen=True)
class Corruption:
    name: str = "clean"
    size: int | tuple[int, int] = 112
    downsampling: str = "bicubic"
    upsampling: str = "bicubic"
    restore_size: bool = True
    quality: int = 65
    subsampling: int = 2
    sigma: float = 3

    def __post_init__(self):
        if self.name not in ("clean", "resolution", "jpeg", "blur"):
            raise ValueError("Unknown corruption")
        # Validate active settings before traversing data; no large allocation.
        if self.name == "resolution":
            object.__setattr__(self, "size", _dimensions(self.size))
            _resampling(self.downsampling)
            _resampling(self.upsampling)
            if not isinstance(self.restore_size, bool):
                raise ValueError("restore_size must be a bool")
        if self.name == "jpeg":
            with Image.new("RGB", (1, 1)) as probe:
                jpeg_compression(probe, self.quality, subsampling=self.subsampling).close()
        if self.name == "blur":
            with Image.new("RGB", (1, 1)) as probe:
                gaussian_blur(probe, self.sigma).close()

    def parameters(self):
        fields = {
            "clean": (),
            "resolution": ("size", "downsampling", "upsampling", "restore_size"),
            "jpeg": ("quality", "subsampling"),
            "blur": ("sigma",),
        }[self.name]
        return {key: getattr(self, key) for key in fields}

    def apply(self, image):
        if self.name == "clean":
            return image.copy()
        if self.name == "resolution":
            return reduce_resolution(image, **self.parameters())
        if self.name == "jpeg":
            return jpeg_compression(image, **self.parameters())
        return gaussian_blur(image, self.sigma)


@dataclass(frozen=True)
class Sample:
    source: Source
    label: str
    relative_path: Path

    @property
    def path(self):
        return self.source.root / self.relative_path

    @property
    def image_id(self):
        return f"{self.source.generator}/{self.source.split}/{self.relative_path.as_posix()}"


@dataclass
class Result:
    sample: Sample
    status: str
    image: Image.Image | None = None
    sha256: str | None = None
    error: str | None = None


def _walk_error(error):
    raise error


def iter_samples(sources):
    """Stable per-directory ordering, no whole-dataset path list and no symlink traversal."""
    sources = sorted(sources, key=lambda s: (s.generator, s.split))
    keys = [(s.generator, s.split) for s in sources]
    if len(keys) != len(set(keys)) or len({s.root for s in sources}) != len(sources):
        raise ValueError("Duplicate source identity or root")
    for source in sources:
        for label in ("ai", "nature"):
            for directory, dirs, names in os.walk(source.root / label, followlinks=False, onerror=_walk_error):
                dirs.sort()
                for name in dirs[:]:
                    path = Path(directory) / name
                    if path.is_symlink():
                        dirs.remove(name)
                        yield Sample(source, label, path.relative_to(source.root))
                for name in sorted(names):
                    path = Path(directory) / name
                    yield Sample(source, label, path.relative_to(source.root))


def iter_processed(sources, corruption, *, limit=None):
    """Yield one Result at a time. Consumer owns/closes each returned image.

    limit counts attempted entries, including skips/errors. A failure never causes
    an unrecorded replacement sample. No RNG, source writes or model preprocessing.
    """
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    for index, sample in enumerate(iter_samples(sources)):
        if limit is not None and index >= limit:
            break
        if sample.path.is_symlink():
            yield Result(sample, "skipped_symlink", error="Symbolic links are not followed")
            continue
        if sample.path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            yield Result(sample, "skipped_unsupported", error="Unsupported extension")
            continue
        digest = None
        try:
            # Hash and decode the same file handle; read hashing chunks, not whole files.
            with sample.path.open("rb") as handle:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
                handle.seek(0)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(handle) as decoded:
                        if decoded.format not in {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}:
                            yield Result(sample, "skipped_unsupported", sha256=digest,
                                         error="Unsupported decoded format")
                            continue
                        if getattr(decoded, "n_frames", 1) != 1:
                            yield Result(sample, "skipped_multiframe", sha256=digest,
                                         error="Animated/multipage inputs require an explicit policy")
                            continue
                        with decoded.convert("RGB") as rgb:
                            image = corruption.apply(rgb)
            yield Result(sample, "ok", image=image, sha256=digest)
        except (OSError, ValueError, UnidentifiedImageError,
                Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            yield Result(sample, "error", sha256=digest, error=f"{type(exc).__name__}: {exc}")
