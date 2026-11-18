"""Shared configuration, atomic files and experiment identity."""
import hashlib
import json
import os
from pathlib import Path
import random

SOURCES = ('Midjourney', 'SD_v1.4', 'SD_v1.5', 'ADM', 'GLIDE', 'Wukong', 'VQDM', 'BigGAN')
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def sha(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_config(path):
    c = read_json(path)
    if 'REPLACE_' in json.dumps(c):
        raise ValueError('Replace all REPLACE_ placeholders in the configuration.')
    for key in ['data_root', 'ufd_repo', 'clip_weights', 'output_dir']:
        p = Path(c[key]).expanduser()
        if not p.is_absolute():
            raise ValueError(f'{key} must be an absolute path.')
        c[key] = str(p.resolve())
    for name in ['sd14_train_dir']:
        p = Path(c[name])
        c[name] = str((p if p.is_absolute() else Path(c['data_root']) / p).resolve())
    if set(c['test_dirs']) != set(SOURCES):
        raise ValueError('test_dirs must contain exactly the eight documented source names.')
    c['test_dirs'] = {s: str((Path(c['test_dirs'][s]) if Path(c['test_dirs'][s]).is_absolute()
                            else Path(c['data_root']) / c['test_dirs'][s]).resolve()) for s in SOURCES}
    if c['seed'] != 42 or c['feature_dim'] != 768 or c['threshold'] != .5:
        raise ValueError('This protocol fixes seed=42, feature_dim=768 and threshold=0.5.')
    for key, expected in {'head_batch_size': 256, 'max_epochs': 50, 'patience': 5, 'min_delta': 1e-4}.items():
        if c[key] != expected:
            raise ValueError(f'This baseline fixes {key}={expected}.')
    for key in ['extraction_workers', 'cpu_threads']:
        if not isinstance(c[key], int) or c[key] < (1 if key == 'cpu_threads' else 0):
            raise ValueError(f'Invalid {key}.')
    if c['class_folders'].keys() != {'real', 'fake'} or len(set(c['class_folders'].values())) != 2:
        raise ValueError('Provide distinct real/fake class folders.')
    for folder in c['class_folders'].values():
        if not folder or Path(folder).name != folder or folder in {'.', '..'}:
            raise ValueError('Class folders must be single directory names.')
    return c


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def save_torch(path, value):
    import torch
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


class RunLock:
    """Prevent two writers; explicit recovery is needed after scheduler termination."""
    def __init__(self, out):
        self.path = Path(out) / '.stage.lock'

    def __enter__(self):
        with self.path.open('x') as stream:
            stream.write(f'pid={os.getpid()} job={os.getenv("SLURM_JOB_ID", "local")}\n')
        return self

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)


def code_identity():
    root = Path(__file__).parent
    return {p.name: sha(p) for p in sorted(root.glob('*.py'))}


def validate_run(c):
    out = Path(c['output_dir'])
    if read_json(out / 'config.json') != c:
        raise ValueError('Configuration differs from prepare. Start a new output directory.')
    binding = read_json(out / 'identity.json')
    if code_identity() != binding['code']:
        raise ValueError('Code changed after prepare. Restore it or prepare a new experiment.')
    if sha(out / 'manifest.json') != binding['manifest_sha256']:
        raise ValueError('Manifest changed after prepare.')
    return out, binding
