"""Origin-checked temporary imports of read-only reference modules."""
from contextlib import contextmanager
import importlib
import sys
from pathlib import Path

from .local_validation import sha


@contextmanager
def team_modules(root, names):
    root = Path(root).resolve(strict=True)
    local_names = {p.stem for p in root.glob('*.py')}
    saved = {n:sys.modules.pop(n) for n in local_names if n in sys.modules}
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(root))
    try:
        modules = {}
        for name in names:
            m = importlib.import_module(name)
            if not Path(m.__file__).resolve().is_relative_to(root):
                raise ValueError('Reference module import escaped source tree')
            modules[name] = m
        yield modules
    finally:
        sys.path.remove(str(root));sys.dont_write_bytecode = old
        for name in local_names:sys.modules.pop(name,None)
        sys.modules.update(saved)


def load_encoder(ref, root, weights, device):
    import torch
    root=Path(root).resolve(strict=True);weights=Path(weights).resolve(strict=True)
    if sha(weights)!=ref.binding['clip_sha256']:raise ValueError('CLIP weight hash mismatch')
    for name,digest in ref.binding['ufd_files'].items():
        if sha(root/name)!=digest:raise ValueError('UFD source mismatch: '+name)
    if 'models' in sys.modules:raise RuntimeError('Use a fresh process for UFD encoder loading')
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(root))
    try:
        from models.clip import clip
        model,_=clip.load(str(weights),device='cpu',jit=False)
    finally:sys.path.remove(str(root))
    visual=model.visual
    if (visual.input_resolution!=224 or visual.output_dim!=768 or
        len(visual.transformer.resblocks)!=24 or tuple(visual.conv1.kernel_size)!=(14,14)):
        raise ValueError('Expected CLIP ViT-L/14')
    return model.float().requires_grad_(False).eval().to(device)
