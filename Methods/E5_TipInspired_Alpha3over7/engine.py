"""E4 branch inference for E5 calibration fallback."""
from pathlib import Path

import numpy as np
import torch

from common import read_json, sha


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 768 or not np.isfinite(x).all():
        raise ValueError('Expected finite 768-dimensional features.')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError('Zero-norm or invalid feature cannot be normalized.')
    return np.ascontiguousarray(x / norms)


def load_head(baseline):
    state = torch.load(Path(baseline) / 'best.pth', map_location='cpu', weights_only=True)
    if set(state) != {'weight', 'bias'} or tuple(state['weight'].shape) != (1, 768) or tuple(state['bias'].shape) != (1,):
        raise ValueError('Expected the unchanged original Linear(768,1) checkpoint.')
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid original classifier parameters.')
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(state)
    return head.requires_grad_(False).eval()


def load_keys(out, device):
    out = Path(out)
    m = read_json(out / 'cache_manifest.json')
    for name, field in [('cache_keys.npy', 'keys_sha256'), ('cache_labels.npy', 'labels_sha256')]:
        if sha(out / name) != m[field]:
            raise ValueError('Cache changed after construction.')
    keys = np.load(out / 'cache_keys.npy', allow_pickle=False)
    labels = np.load(out / 'cache_labels.npy', allow_pickle=False)
    if (keys.shape != (32, 768) or labels.shape != (32,) or keys.dtype != np.float32
            or not np.isfinite(keys).all() or not np.allclose(np.linalg.norm(keys, axis=1), 1, atol=1e-6)
            or labels.tolist() != [0]*16 + [1]*16):
        raise ValueError('Invalid 16-shot cache.')
    return torch.from_numpy(keys).to(device), torch.from_numpy(labels).to(device)


def score_block(head, raw, keys, labels, query_batch=128):
    """Original head receives raw CPU features; only cache similarity uses unit vectors."""
    if len(raw) > 1024:
        raise ValueError('Original head batch must not exceed 1024.')
    query = normalize(raw)
    with torch.no_grad():
        z = head(torch.from_numpy(np.ascontiguousarray(raw))).flatten()
        p_original = z.sigmoid().numpy()  # Preserve original float32 sigmoid behavior.
        supports = []
        for start in range(0, len(raw), query_batch):
            q = torch.from_numpy(query[start:start+query_batch]).to(keys.device)
            similarity = (q @ keys.T).clamp(-1, 1)
            weights = torch.exp(-5.5 * (1 - similarity))
            supports.append(torch.stack([weights[:, labels == y].sum(dim=1, dtype=torch.float64)
                                         for y in (0, 1)], dim=1).cpu().numpy())
    u = np.concatenate(supports)
    final_logit = z.numpy().astype(np.float64) + u[:, 1] - u[:, 0]
    p_cache = torch.from_numpy(u[:, 1]-u[:, 0]).sigmoid().numpy()
    p_final = torch.from_numpy(final_logit).sigmoid().numpy()
    result = np.column_stack([z.numpy(), p_original, u, final_logit, p_cache, p_final])
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite branch or fused score.')
    return result
