#!/usr/bin/env python3
"""Export completed results without baseline feature caches or large copied manifests."""
import argparse
from pathlib import Path
import tarfile

from common import SEEDS, read_json, sha


def export_results(results, output):
    root, target = Path(results).resolve(), Path(output).resolve()
    if target.exists() or target.is_relative_to(root):
        raise ValueError('Choose a new archive path outside the result directory.')
    if (root / '.stage.lock').exists() or read_json(root / 'completed.json')['status'] != 'passed':
        raise ValueError('Results must be complete with no active writer.')
    for seed in SEEDS:
        d = root / f'seed_{seed}'
        done = read_json(d / 'completed.json')
        for name, key in [('predictions.csv', 'predictions_sha256'), ('best.pth', 'checkpoint_sha256'),
                          ('metrics_by_source.csv', 'metrics_sha256'), ('summary.json', 'summary_sha256'),
                          ('threshold.json', 'threshold_sha256')]:
            if sha(d / name) != done[key]:
                raise ValueError(f'Completed result checksum mismatch: {d / name}')
        for name, digest in done['artifacts_sha256'].items():
            if sha(d / name) != digest:
                raise ValueError(f'Completed figure/report checksum mismatch: {d / name}')
    omitted = {'manifest.json', 'test_manifest.json', 'last.pth', 'ae_last.pth', '.stage.lock'}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.tmp')
    try:
        with tarfile.open(temp, 'w:gz') as archive:
            for p in sorted(root.rglob('*')):
                if (p.is_file() and p.name not in omitted and not p.name.endswith('.tmp')
                        and '__pycache__' not in p.parts):
                    archive.add(p, arcname=str(Path(root.name) / p.relative_to(root)), recursive=False)
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    print(f'Exported completed results: {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    export_results(args.results, args.output)


if __name__ == '__main__':
    main()
