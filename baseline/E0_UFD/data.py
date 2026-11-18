"""Full-data audit, deterministic split and augmentation-free image decoding."""
import csv
import hashlib
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image

from common import MEAN, STD, SOURCES, code_identity, identity, read_json, save_json, sha


def scan(root, folders):
    rows = []
    for label, key in [(0, 'real'), (1, 'fake')]:
        directory = Path(root) / folders[key]
        if not directory.is_dir():
            raise FileNotFoundError(f'Missing class directory: {directory}')
        paths = sorted(p for p in directory.rglob('*') if p.is_file()
                       and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
        if not paths:
            raise ValueError(f'No supported images in {directory}')
        rows += [{'path': str(p.resolve()), 'label': label} for p in paths]
    return rows


def inspect_image(path):
    with Image.open(path) as image:
        image.load()
        rgb = image.convert('RGB')
        pixel = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    return {'sha256': sha(path), 'pixel_sha256': pixel}


def audit(rows, seen=None):
    seen = {} if seen is None else seen
    accepted, rejected = [], []
    for i, row in enumerate(rows):
        try:
            metadata = inspect_image(row['path'])
        except Exception as error:
            rejected.append({**row, 'reason': 'unreadable_image', 'error_type': type(error).__name__})
            continue
        pixel = metadata['pixel_sha256']
        if pixel in seen:
            prior = seen[pixel]
            if prior['label'] != row['label']:
                raise ValueError(f'Conflicting labels for identical image content: {row["path"]}')
            rejected.append({**row, 'reason': 'exact_duplicate', 'canonical_path': prior['path']})
        else:
            seen[pixel] = row
            accepted.append({**row, **metadata})
        if (i + 1) % 10000 == 0:
            print(f'Audit progress: {i+1}/{len(rows)} images', flush=True)
    return accepted, rejected


def split_rows(rows, seed=42):
    rng = random.Random(seed)
    splits = {'train': [], 'validation': [], 'calibration': []}
    for label in (0, 1):
        subset = sorted((r for r in rows if r['label'] == label), key=lambda r: r['path'])
        if len(subset) < 20:
            raise ValueError('At least 20 eligible images per class are required.')
        rng.shuffle(subset)
        hold = len(subset) // 20
        splits['validation'] += subset[:hold]
        splits['calibration'] += subset[hold:2 * hold]
        splits['train'] += subset[2 * hold:]
    return splits


def prepare(c):
    out = Path(c['output_dir'])
    if out.exists():
        raise FileExistsError('Output directory already exists; choose a fresh directory.')
    repo = Path(c['ufd_repo'])
    if not (repo / 'models/clip/clip.py').is_file() or not Path(c['clip_weights']).is_file():
        raise FileNotFoundError('UFD checkout or local CLIP weights are missing.')
    raw = scan(c['sd14_train_dir'], c['class_folders'])
    eligible, rejected = audit(raw)
    splits = split_rows(eligible, c['seed'])
    test_paths = {s: scan(c['test_dirs'][s], c['class_folders']) for s in SOURCES}
    training_paths = {r['path'] for r in raw}
    for source, rows in test_paths.items():
        if training_paths.intersection(r['path'] for r in rows):
            raise ValueError(f'Official test/train path overlap: {source}')
    out.mkdir(parents=True, exist_ok=False)
    manifest = {**splits, 'test_paths': test_paths}
    save_json(out / 'config.json', c)
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'excluded_training_images.json', rejected)
    counts = {name: {'real': sum(r['label'] == 0 for r in rows),
                     'fake': sum(r['label'] == 1 for r in rows), 'total': len(rows)}
              for name, rows in splits.items()}
    counts['raw_training_count'] = len(raw)
    counts['excluded_count'] = len(rejected)
    save_json(out / 'counts.json', counts)
    with (out / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'path', 'label', 'sha256', 'pixel_sha256'])
        writer.writeheader()
        for name, rows in splits.items():
            writer.writerows({'split': name, **r} for r in rows)
    ufd_files = {str(p.relative_to(repo)): sha(p) for p in sorted(repo.rglob('*.py'))}
    save_json(out / 'identity.json', {'manifest_sha256': sha(out / 'manifest.json'),
              'clip_sha256': sha(c['clip_weights']), 'ufd_files': ufd_files,
              'code': code_identity(), 'preprocessing': 'RGB, whole-image bicubic 224x224, CLIP normalization, float32'})
    snapshot = out / 'code_snapshot'
    snapshot.mkdir()
    for p in Path(__file__).parent.iterdir():
        if p.is_file() and p.suffix in {'.py', '.txt', '.json', '.sbatch'}:
            shutil.copy2(p, snapshot / p.name)
    print(f'Prepare completed. Counts: {counts}', flush=True)


def prepare_tests(c, out):
    if (out / 'test_manifest.json').exists():
        saved = read_json(out / 'test_manifest.json')
        if saved['binding'] != sha(out / 'manifest.json'):
            raise ValueError('Test manifest belongs to another experiment.')
        return saved['rows']
    manifest = read_json(out / 'manifest.json')
    training_pixels = {r['pixel_sha256'] for key in ['train', 'validation', 'calibration'] for r in manifest[key]}
    tests, rejected = {}, {}
    for source in SOURCES:
        rows, excluded = audit(manifest['test_paths'][source])
        if any(r['pixel_sha256'] in training_pixels for r in rows):
            raise ValueError(f'Exact content overlap between official test and SD training data: {source}')
        if any(not any(r['label'] == label for r in rows) for label in (0, 1)):
            raise ValueError(f'Test source lacks one class: {source}')
        tests[source], rejected[source] = rows, excluded
    save_json(out / 'test_manifest.json', {'binding': sha(out / 'manifest.json'), 'rows': tests})
    save_json(out / 'excluded_test_images.json', rejected)
    return tests


def rgb_input(path):
    with Image.open(path) as source:
        source.load()
        return source.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC)


class ImageRows:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        row = self.rows[i]
        if sha(row['path']) != row['sha256']:
            raise ValueError(f'Image changed after audit: {row["path"]}')
        values = np.asarray(rgb_input(row['path']), dtype=np.float32) / 255
        values = (values - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
        return torch.from_numpy(values.transpose(2, 0, 1).copy())
