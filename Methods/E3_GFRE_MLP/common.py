"""Immutable experiment protocol, atomic output and reproducible random state."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random

SOURCES = ('Midjourney', 'SD_v1.4', 'SD_v1.5', 'ADM', 'GLIDE', 'Wukong', 'VQDM', 'BigGAN')
SEEDS = (42, 43, 44)
ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def save_torch(path, value):
    import torch
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    temp.replace(path)


def code_identity():
    return {p.name: sha(p) for p in sorted(ROOT.glob('*.py'))} | {
        name: sha(ROOT / name) for name in ('experiment.json', 'expected_baseline.json')}


def environment():
    result = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('torch', 'numpy', 'Pillow', 'matplotlib', 'scikit-learn'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not_installed'
    return result


def load_config(path):
    c = read_json(path)
    expected = {'baseline_dir', 'output_dir', 'image_root', 'device', 'cpu_threads'}
    if set(c) != expected or 'REPLACE_' in json.dumps(c):
        raise ValueError('Use the five documented config fields and replace every REPLACE_ placeholder.')
    for key in ('baseline_dir', 'output_dir', 'image_root'):
        p = Path(c[key]).expanduser()
        if not p.is_absolute():
            raise ValueError(f'{key} must be absolute.')
        c[key] = str(p.resolve())
    if c['device'] not in ('cuda', 'cpu'):
        raise ValueError('device must be cuda or cpu; there is no silent device fallback.')
    if type(c['cpu_threads']) is not int or c['cpu_threads'] < 1:
        raise ValueError('cpu_threads must be a positive integer.')
    if not Path(c['baseline_dir']).is_dir() or not Path(c['image_root']).is_dir():
        raise FileNotFoundError('baseline_dir and image_root must exist.')
    if Path(c['output_dir']).is_relative_to(Path(c['baseline_dir'])):
        raise ValueError('Use an independent output directory outside the baseline directory.')
    return c


def seed_all(seed):
    import numpy as np
    import torch
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class RunLock:
    def __init__(self, directory):
        self.path = Path(directory) / '.stage.lock'

    def __enter__(self):
        with self.path.open('x') as stream:
            stream.write(f'pid={os.getpid()} job={os.getenv("SLURM_JOB_ID", "local")}\n')
        return self

    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)
