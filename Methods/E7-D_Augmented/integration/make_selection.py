"""Generate a deterministic balanced selection.json bound to the E0 manifests.

Reuses local_validation.select_balanced (hash-ranked per split and class) so a
larger selection with the same seed is a strict superset of the earlier 800/200
pilot. Content is deduplicated across train and validation via pixel_sha256.
"""
import argparse
from pathlib import Path

from .local_validation import Reference, select_balanced, write, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-per-class', type=int, required=True)
    p.add_argument('--val-per-class', type=int, required=True)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.train_per_class < 1 or a.val_per_class < 1:
        p.error('Positive per-class counts required')
    ref = Reference(a.baseline)
    root = Path(ref.config['data_root'])
    excluded = set()
    rows = []
    for split, per_class in (('train', a.train_per_class), ('validation', a.val_per_class)):
        rows.extend(select_balanced(ref.dev[split], per_class, a.seed, split, root, excluded))
    selection = dict(seed=a.seed, selection='sha256-ranked per split and class',
                     manifest_sha256=sha(ref.root / 'manifest.json'),
                     test_manifest_sha256=sha(ref.root / 'test_manifest.json'), rows=rows)
    write(a.output, selection)
    print(f'wrote {len(rows)} rows: train {2 * a.train_per_class}, validation {2 * a.val_per_class}', flush=True)


if __name__ == '__main__':
    main()
