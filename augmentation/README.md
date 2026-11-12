# Data Augmentation & Robustness

Reusable test-time image corruptions for GenImage: resolution reduction, JPEG compression and Gaussian blur. All functions accept PIL images, return new images and leave originals unchanged. No model, trainer, checkpoint or dataset is bundled.

## Files

| File | Purpose |
| --- | --- |
| `image_augmentations.py` | Three configurable deterministic PIL transformations |
| `pipeline.py` | Streaming source mapping, string labels, stable IDs and per-image failure records |
| `batch.py` | Bounded CLI, JSONL audit reports and optional PNG export |
| `smoke_test.py` | Four temporary synthetic images under ai/nature through all conditions |
| `test_augmentations.py` | Guarded visual example that saves four images to the working directory |
| `../tests/test_image_augmentations.py` | Transformation tests |
| `../tests/test_pipeline.py` | Pipeline and CLI integration tests |

## Dependencies and checks

Python 3.10+ and Pillow are required. Tested locally with Python 3.14.7 and Pillow 12.3.0. `augmentation/requirements.txt` pins the tested Pillow version; use a separate development environment rather than changing the baseline environment. No PyTorch, GPU, pytest or downloaded images are needed for these checks.

From the repository root:

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m augmentation.smoke_test
python3 -B -m augmentation.batch --help
```

The smoke test creates four tiny RGB/grayscale examples in a temporary GenImage-style directory. It checks Original, JPEG, Blur and Resolution conditions, paired IDs and unchanged source hashes, then removes all examples. Synthetic labels test software interfaces, not detection accuracy. The original visual example can still be run from a temporary working directory to avoid overwriting its output images.

## Transformation API

```python
from augmentation.image_augmentations import reduce_resolution, jpeg_compression, gaussian_blur

# image is a PIL Image; no input is modified.
low = reduce_resolution(image, (112, 84), downsampling="bicubic", upsampling="bicubic")
jpeg = jpeg_compression(image, quality=65, subsampling=2)
blurred = gaussian_blur(image, sigma=3)
```

- Resolution: default `size=112` means 112x112; a pair means explicit width/height. Downsampling and upsampling independently support nearest/bilinear/bicubic/lanczos. By default the result is restored to the original dimensions. `restore_size=False` returns the reduced image. Targets exceeding either original dimension are rejected. The square convention is retained from the initial module; an aspect-preserving evaluation policy remains a team decision.
- JPEG: integer quality 1–95, default 65. Subsampling 0/1/2 selects 4:4:4 / 4:2:2 / 4:2:0. Encoding/decoding happens in memory and returns RGB; no source file is overwritten.
- Blur: finite non-negative Pillow GaussianBlur radius (`sigma`), default 3. Zero returns an unchanged copy. This is Pillow blur, not the SciPy implementation in `baseline/validate.py`; numerical equivalence is not claimed.

The evaluation adapter converts **all** decoded inputs to RGB, including clean. No EXIF transpose or model preprocessing is applied. Alpha is dropped according to Pillow RGB conversion. The low-level resolution/blur functions otherwise preserve input modes supported by Pillow.

## GenImage directory mapping

Each `Source` points directly to an existing split directory containing both `ai/` and `nature/`. Outer generator/archive names are not assumed. Nested class subdirectories are supported. Other split-root siblings are ignored.

```text
/path/to/generator/val/
├── ai/
│   └── ...original images...
└── nature/
    └── ...original images...
```

Labels remain `ai` and `nature` strings; numeric model label mapping is deliberately left to inference integration. Stable IDs are `generator/split/class/relative-image-path`. Generator and split aliases start with an ASCII letter/digit, followed by letters/digits, `_`, `.` or `-`.

## Bounded CLI example

```sh
python3 -B -m augmentation.batch \
  --source SD_v1.4=/path/to/sd14/val \
  --split val --corruption jpeg --quality 65 --subsampling 2 \
  --limit 8 --report outputs/sd14-val-jpeg65.jsonl
```

Use `--corruption clean` for Original, `--corruption blur --sigma 3` for blur, or `--corruption resolution --size 112 --downsampling bicubic --upsampling bicubic` for resolution. `--size 112 84` uses a rectangular target; `--no-restore-size` disables restoration. Examples are smoke parameters, not an approved experimental grid.

Repeat `--source GENERATOR=SPLIT_ROOT` for additional generators. Duplicate identities or source roots are rejected. `--split` records metadata only; it does not infer or verify train/test roles.

Default limit is **8 attempted entries across the entire run**, not per class/generator. Sources are sorted by generator/split, then ai before nature, then sorted directory traversal and filenames. A bounded prefix may contain only ai images. It is not a balanced evaluation sample. Errors/skips consume the limit; no replacement samples are silently selected. `--all` explicitly permits full traversal. Use agreed fixed manifests and splits for actual model comparisons; balanced manifest selection is not part of this module.

By default no processed images are saved. Add `--output-dir outputs/jpeg65-images` only if necessary. Outputs are lossless PNGs at `OUTPUT/generator/split/class/original-relative-name.ext.png`, retaining extensions to avoid stem collisions. Use distinct output directories for different conditions. Reports and exported files refuse overwrite; output images must be disjoint from source splits, and reports must be outside input splits and image output directories. Symlink escapes are rejected. A failed export may leave a partial file; inspect its error and use a fresh run directory.

Processing streams one image at a time, using memory for the current image(s), a 1 MiB hashing buffer and the current directory listing, not the entire dataset. Very large individual images still require their decoded memory. SHA-256 hashing adds a sequential input read; JSONL storage grows with attempted entries. Supported extensions are JPG/JPEG, PNG, WebP, BMP and TIF/TIFF, case-insensitive. Decoded formats are checked. Unsupported files, symlinks, animated/multipage images and decoding/parameter failures are recorded per image. Pillow decompression-bomb protections remain enabled. Fatal traversal/report errors stop the run explicitly.

## Audit output and in-memory use

Reports contain a run record (parameters, source mappings, Python/Pillow/JPEG codec versions, ordering, limit, UUID/time), one image record per attempted entry (stable ID, label, source hash when available, status/error and optional output path), then a summary on completion. These are augmentation records, **not model predictions**. Exit codes are 0 for non-empty all-success runs, 1 for skips/errors or empty splits, and 2 for configuration/fatal I/O errors. Interrupted runs may lack the summary.

No RNG is used. Repeatability requires identical files, configuration and environment, including codec versions; timestamps and run UUIDs intentionally differ. Sources must remain stable during processing.

```python
from pathlib import Path
from augmentation.pipeline import Source, Corruption, iter_processed

source = Source("SD_v1.4", "val", Path("/path/to/sd14/val"))
for result in iter_processed([source], Corruption("jpeg", quality=65), limit=8):
    try:
        if result.status == "ok":
            image_id = result.sample.image_id
            # Pass result.image to the agreed model preprocessing here.
        else:
            print(result.sample.image_id, result.status, result.error)
    finally:
        if result.image is not None:
            result.image.close()
```

Consumers own returned images and must close them; accumulating results defeats streaming memory bounds.

## Planned model integration

This change does not alter baseline files or execute E0/E2 experiments. A separate future adapter will apply perturbations before each experiment's exact frozen encoder/preprocessing, then load its existing trained classifier and fixed threshold. Transformed images must be re-encoded; clean-image feature caches cannot be reused for them. Original feature/score parity, encoder and checkpoint identities, audited test manifests, numeric labels and threshold rules must be confirmed before real evaluation. Training-time augmentation is a separate workflow owned by the agreed training implementation. No thresholds or hyperparameters are selected by this module.

Use the team's agreed original GenImage source and fixed splits; do not substitute mirrors, tune on evaluation images or commit data, feature caches, checkpoints or generated outputs.
