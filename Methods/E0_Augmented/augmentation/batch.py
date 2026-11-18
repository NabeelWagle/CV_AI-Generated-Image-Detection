"""Bounded CLI smoke processing; full traversal requires --all."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import uuid

from PIL import __version__ as pillow_version, features

from .pipeline import Corruption, Source, iter_processed


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--source", action="append", required=True, metavar="GENERATOR=SPLIT_ROOT")
    result.add_argument("--split", required=True, help="Explicit split identity; no split is inferred or created")
    result.add_argument("--corruption", choices=("clean", "resolution", "jpeg", "blur"), default="clean")
    result.add_argument("--size", nargs="+", type=_positive, default=[112], metavar="N")
    result.add_argument("--downsampling", choices=("nearest", "bilinear", "bicubic", "lanczos"), default="bicubic")
    result.add_argument("--upsampling", choices=("nearest", "bilinear", "bicubic", "lanczos"), default="bicubic")
    result.add_argument("--no-restore-size", action="store_true")
    result.add_argument("--quality", type=int, default=65)
    result.add_argument("--subsampling", type=int, choices=(0, 1, 2), default=2)
    result.add_argument("--sigma", type=float, default=3)
    bound = result.add_mutually_exclusive_group()
    bound.add_argument("--limit", type=_positive, default=8, help="Attempted entries across all sources; default 8")
    bound.add_argument("--all", action="store_true", help="Explicitly allow complete traversal")
    result.add_argument("--report", type=Path, default=Path("outputs/robustness.jsonl"))
    result.add_argument("--output-dir", type=Path, help="Optional lossless PNG export; default is in memory only")
    return result


def _within(path, parent):
    return path == parent or parent in path.parents


def _write_json(handle, record):
    handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def run(args):
    sources = []
    for entry in args.source:
        generator, sep, directory = entry.partition("=")
        if not sep or not directory:
            raise ValueError("--source must be GENERATOR=SPLIT_ROOT")
        sources.append(Source(generator, args.split, Path(directory)))
    keys = [(s.generator, s.split) for s in sources]
    if len(set(keys)) != len(keys) or len({s.root for s in sources}) != len(sources):
        raise ValueError("Duplicate source identity or root")
    if len(args.size) not in (1, 2):
        raise ValueError("--size takes one integer or width height")
    corruption = Corruption(args.corruption, size=args.size[0] if len(args.size) == 1 else tuple(args.size),
                            downsampling=args.downsampling, upsampling=args.upsampling,
                            restore_size=not args.no_restore_size, quality=args.quality,
                            subsampling=args.subsampling, sigma=args.sigma)
    report = args.report.resolve()
    output = args.output_dir.resolve() if args.output_dir else None
    for source in sources:
        if _within(report, source.root):
            raise ValueError("Report must be outside all source split directories")
        if output and (_within(output, source.root) or _within(source.root, output)):
            raise ValueError("Output image directory must be disjoint from all source splits")
    if output and _within(report, output):
        raise ValueError("Keep report outside the output image directory")
    limit = None if args.all else args.limit
    report.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with report.open("x", encoding="utf-8") as handle:
        _write_json(handle, {
            "record_type": "run", "schema_version": 1, "run_id": str(uuid.uuid4()),
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "corruption": corruption.name, "parameters": corruption.parameters(),
            "sources": [{"generator": s.generator, "split": s.split, "root": str(s.root)} for s in sources],
            "limit": limit, "output_dir": str(output) if output else None,
            "python": platform.python_version(), "pillow": pillow_version,
            "jpeg_codec": features.version_codec("jpg"),
            "decode_policy": "RGB; no EXIF orientation transpose; single-frame only",
            "ordering": "generator/split sorted; ai then nature; sorted os.walk directories/files",
        })
        for result in iter_processed(sources, corruption, limit=limit):
            saved_path = None
            try:
                if result.image is not None and output:
                    # Retain the original extension before appending .png to avoid stem collisions.
                    destination = output / (result.sample.image_id + ".png")
                    # Refuse pre-existing/symlinked paths, including parent symlinks.
                    if not _within(destination.resolve(), output):
                        raise ValueError("Output path escapes output directory")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as target:
                        result.image.save(target, format="PNG")
                    saved_path = str(destination)
            except (OSError, ValueError) as exc:
                result = replace(result, status="error_export", error=f"{type(exc).__name__}: {exc}")
            finally:
                if result.image is not None:
                    result.image.close()
            counts[result.status] += 1
            _write_json(handle, {
                "record_type": "image", "image_id": result.sample.image_id,
                "generator": result.sample.source.generator, "split": result.sample.source.split,
                "label": result.sample.label, "relative_path": result.sample.relative_path.as_posix(),
                "source_sha256": result.sha256, "status": result.status,
                "error": result.error, "output_path": saved_path,
            })
        _write_json(handle, {"record_type": "summary", "counts": dict(counts), "attempted": sum(counts.values())})
    print(json.dumps({"report": str(report), "counts": dict(counts)}, sort_keys=True))
    return 0 if counts.get("ok", 0) > 0 and sum(counts.values()) == counts["ok"] else 1


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as exc:
        print(f"Batch configuration/I/O error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
