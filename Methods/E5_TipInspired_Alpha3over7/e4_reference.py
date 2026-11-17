"""Validate a completed E4 result and its locked artifacts."""
from pathlib import Path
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
