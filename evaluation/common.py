"""Resolve paths at runtime; importing this module needs only Python stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / 'configs/pretrained_val.json'

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def add_shared_arguments(parser):
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--workspace', type=Path, default=None,
                        help='Private workspace; overrides EVAL_WORKSPACE and config')

def validate_run_name(name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name):
        raise ValueError('Run name must be a safe single path component')
    return name

def canonical_configuration(value):
    """Match the JSON representation used on disk (not tuple/list identity)."""
    return json.loads(json.dumps(value,sort_keys=True))

def _resolve(path, base):
    path = Path(os.path.expandvars(str(path))).expanduser()
    return path.resolve() if path.is_absolute() else (base/path).resolve()

def load_settings(config=DEFAULT_CONFIG, workspace=None, ufd_root=None):
    config = _resolve(config,REPO_ROOT)
    spec = json.loads(config.read_text(encoding='utf-8'))
    workspace = _resolve(workspace or os.environ.get('EVAL_WORKSPACE') or spec.get('workspace','.'),REPO_ROOT)
    keys = ('archive','manifest','output_root','head_checkpoint','clip_checkpoint','model_provenance')
    settings = {key:_resolve(spec[key],workspace) for key in keys}
    settings.update(workspace=workspace,config=config,spec=spec)
    settings['ufd_root'] = _resolve(ufd_root or os.environ.get('UFD_ROOT') or spec['ufd_root'],workspace)
    settings['data_provenance'] = settings['manifest'].parent/'data_provenance.json'
    return settings
