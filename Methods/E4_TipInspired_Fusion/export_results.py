#!/usr/bin/env python3
"""Export completed E4 results without reusable score chunks or duplicated large manifests."""
import argparse
from pathlib import Path
import tarfile

from common import read_json, sha


def verify_results(root):
    root = Path(root)
    done = read_json(root / 'completed.json')
    if done['status'] != 'passed' or done['experiment'] != 'E4' or done['seed'] != 42:
        raise ValueError('Expected complete E4 seed 42 results.')
    if sha(root / 'models_locked.json') != done['models_locked_sha256']:
        raise ValueError('Model lock changed.')
    for name, digest in read_json(root / 'models_locked.json')['files'].items():
        if sha(root / name) != digest:
            raise ValueError(f'Locked input changed: {name}')
    for name, digest in done['artifacts_sha256'].items():
        if sha(root / name) != digest:
            raise ValueError(f'Completed output changed: {name}')


def export_results(root, target):
    root, target = Path(root).resolve(), Path(target).resolve()
    if (root / '.stage.lock').exists():
        raise ValueError('A run lock exists; do not export an active run.')
    verify_results(root)
    if target.exists() or target.is_relative_to(root):
        raise ValueError('Choose a new archive path outside the result directory.')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.tmp')
    try:
        with tarfile.open(temp, 'w:gz') as archive:
            for p in sorted(root.rglob('*')):
                if (p.is_file() and not {'score_chunks','__pycache__'}.intersection(p.relative_to(root).parts)
                        and p.name not in ('manifest.json','test_manifest.json','.stage.lock')
                        and not p.name.endswith('.tmp')):
                    archive.add(p, arcname=str(Path(root.name) / p.relative_to(root)), recursive=False)
        temp.replace(target)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    print(f'Exported E4 results: {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    export_results(args.results, args.output)


if __name__ == '__main__':
    main()
