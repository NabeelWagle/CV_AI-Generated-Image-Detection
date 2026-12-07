"""Read-only full-manifest checker for the formal E0 data root.

It verifies identity binding, path mapping, labels, class balance, split/test
content overlap and (optionally) a deterministic sample or all file hashes.
It never writes to the data tree, decodes only the requested sample and does not
run CLIP or training.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from .local_validation import Reference, relative, sha


def pixel_sha(path):
    with Image.open(path) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Multiframe image')
        with image.convert('RGB') as rgb:
            return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def sampled(n, count):
    if count <= 0 or count >= n:
        return list(range(n))
    step = n / count
    return sorted({min(n - 1, int(i * step)) for i in range(count)})


def check_rows(split, rows, image_root, data_root, *, verify, sample, limit, problems):
    selected = range(min(limit, len(rows))) if limit else range(len(rows))
    verify_set = set(selected) if verify else set(sampled(len(rows), sample)) if sample else set()
    checked = 0
    for i in selected:
        row = rows[i]
        try:
            rel = relative(row, data_root)
            candidate = image_root / rel
            target = candidate.resolve(strict=True)
            if not target.is_file():
                raise ValueError('Not a regular file')
            if i in verify_set:
                if sha(target) != row['sha256']:
                    raise ValueError('File SHA256 mismatch')
                if pixel_sha(target) != row['pixel_sha256']:
                    raise ValueError('Decoded-pixel SHA256 mismatch')
            checked += 1
        except (OSError, ValueError, KeyError) as exc:
            problems.append(dict(split=split, relative_path=row.get('relative_path', ''),
                                 status='failed', error=f'{type(exc).__name__}: {exc}'))
        if (i + 1) % 10000 == 0:
            print(f'{split}: {i + 1}/{len(rows)}', flush=True)
    return checked


def check(args):
    ref = Reference(args.baseline)
    image_root = Path(args.image_root).resolve(strict=True)
    data_root = Path(ref.config['data_root'])
    problems = []
    split_summary = {}
    pixel_sets = {}
    for name in ('train', 'validation', 'calibration'):
        rows = ref.dev[name]
        labels = Counter(row['label'] for row in rows)
        if set(labels) != {0, 1}:
            problems.append(dict(split=name, relative_path='', status='failed', error='Both classes required'))
        pixels = [row.get('pixel_sha256') for row in rows]
        if any(not isinstance(value, str) or not value for value in pixels):
            problems.append(dict(split=name, relative_path='', status='failed', error='Missing pixel_sha256'))
        if len(set(pixels)) != len(pixels):
            problems.append(dict(split=name, relative_path='', status='failed', error='Duplicate content in split'))
        pixel_sets[name] = set(pixels)
        checked = check_rows(name, rows, image_root, data_root,
                             verify=args.verify_hashes, sample=args.sample,
                             limit=args.limit, problems=problems)
        split_summary[name] = {'rows': len(rows), 'checked': checked, 'real': labels.get(0, 0),
                               'fake': labels.get(1, 0)}
    for a, b in (('train', 'validation'), ('train', 'calibration'), ('validation', 'calibration')):
        overlap = pixel_sets[a] & pixel_sets[b]
        if overlap:
            problems.append(dict(split=f'{a}/{b}', relative_path='', status='failed',
                                 error=f'Content overlap: {len(overlap)}'))
    if args.include_test:
        test_summary = {}
        for source, rows in ref.tests.items():
            labels = Counter(row['label'] for row in rows)
            if set(labels) != {0, 1}:
                problems.append(dict(split=f'test_{source}', relative_path='', status='failed',
                                     error='Both classes required'))
            pixels = {row.get('pixel_sha256') for row in rows}
            if len(pixels) != len(rows):
                problems.append(dict(split=f'test_{source}', relative_path='', status='failed',
                                     error='Duplicate content in test source'))
            overlap = pixels & set().union(*pixel_sets.values())
            if overlap:
                problems.append(dict(split=f'test_{source}', relative_path='', status='failed',
                                     error=f'Content overlap with development: {len(overlap)}'))
            checked = check_rows(f'test_{source}', rows, image_root, data_root,
                                 verify=args.verify_hashes, sample=args.sample,
                                 limit=args.limit, problems=problems)
            test_summary[source] = {'rows': len(rows), 'checked': checked,
                                    'real': labels.get(0, 0), 'fake': labels.get(1, 0)}
    else:
        test_summary = None
    summary = {'status': 'passed' if not problems else 'failed',
               'baseline': str(ref.root), 'image_root': str(image_root),
               'manifest_sha256': sha(ref.root / 'manifest.json'),
               'test_manifest_sha256': sha(ref.root / 'test_manifest.json'),
               'mode': ('all-hashes' if args.verify_hashes else
                        f'sample-{args.sample}' if args.sample else 'paths-and-metadata'),
               'partial_limit': args.limit, 'splits': split_summary,
               'tests': test_summary, 'problems': len(problems)}
    return summary, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True,
                        help='Read-only full_20261104_220415 directory')
    parser.add_argument('--image-root', type=Path, required=True,
                        help='Root containing the GenImage relative layout')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--sample', type=int, default=0,
                        help='Deterministically hash this many rows per split')
    parser.add_argument('--verify-hashes', action='store_true', help='Hash every selected row')
    parser.add_argument('--include-test', action='store_true', help='Also check the eight test sources')
    parser.add_argument('--limit', type=int, default=0, help='Check only the first N rows per split (smoke)')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output directory must be new')
    if args.sample < 0 or args.limit < 0:
        raise ValueError('sample/limit must be non-negative')
    if args.sample and args.verify_hashes:
        raise ValueError('Use either --sample or --verify-hashes')
    summary, problems = check(args)
    args.output.mkdir(parents=True)
    with (args.output / 'manifest_check.json').open('w') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (args.output / 'problems.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['split', 'relative_path', 'status', 'error'])
        writer.writeheader()
        writer.writerows(problems)
    print(json.dumps(summary, indent=2))
    if problems:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
