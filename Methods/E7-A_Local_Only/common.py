"""Shared result identities and metadata."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

SOURCES = ('Midjourney', 'SD_v1.4', 'SD_v1.5', 'ADM', 'GLIDE', 'Wukong', 'VQDM', 'BigGAN')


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


def environment():
    result = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('torch', 'numpy', 'Pillow', 'matplotlib', 'scikit-learn'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not_installed'
    return result
