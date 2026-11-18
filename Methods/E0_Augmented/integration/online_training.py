"""Training-only, disk-free image perturbation bridge for E0 train_arrays.

No implicit training policy, downloads, or encoder loading. Encoder and protocol
must be supplied by the caller after checking the original experiment identity.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from augmentation.pipeline import Corruption
from integration.ufd_adapter import MEAN, STD


def e0_tensor(image):
    """Exact E0 numpy preprocessing; deliberately not UFD CenterCrop."""
    import torch
    with image.resize((224, 224), Image.Resampling.BICUBIC) as resized:
        values = np.asarray(resized, dtype=np.float32) / 255
        values = (values - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
        return torch.from_numpy(values.transpose(2, 0, 1).copy())


class TrainingPolicy:
    def __init__(self, choices, seed=42, small_image_policy="fail"):
        if small_image_policy not in ("fail", "clean_fallback"):
            raise ValueError("Invalid small image policy")
        self.small_image_policy = small_image_policy
        if type(seed) is not int:
            raise ValueError('seed must be an integer')
        self.seed = seed
        self.choices = []
        total = 0.
        for choice in choices:
            weight = choice['probability']
            if isinstance(weight, bool) or not np.isfinite(weight) or weight <= 0:
                raise ValueError('probabilities must be finite and positive')
            corruption = Corruption(**choice['corruption'])
            total += weight
            self.choices.append((float(weight), corruption))
        if not self.choices or not np.isclose(total, 1., atol=1e-12, rtol=0):
            raise ValueError('probabilities must sum to one')

    def select(self, image_id):
        # Stable across workers, call order and Python processes; unchanged per epoch.
        token = json.dumps([self.seed, image_id], ensure_ascii=False).encode()
        value = int.from_bytes(hashlib.sha256(token).digest()[:8], 'big') / 2**64
        cumulative = 0.
        for probability, corruption in self.choices:
            cumulative += probability
            if value < cumulative:
                return corruption
        return self.choices[-1][1]

    def metadata(self):
        return {'seed': self.seed, 'selection': 'sha256(seed, relative_path); fixed across epochs',
                'choices': [{'probability': p, 'corruption': {'name': c.name, **c.parameters()}}
                            for p, c in self.choices],
                'small_image_policy': self.small_image_policy,
                'feature_cache': False, 'augmented_images_saved': False}


class OnlineTrainingFeatures:
    """Array-like training input accepted by the team's unchanged train_arrays.

Only manifest['train'] is admitted. Every request freshly encodes images;
validation/calibration/test caches remain outside this object.
"""
    def __init__(self, manifest, old_root, image_root, encoder, policy, *,
                 device='cpu', encode_batch_size=16):
        if type(encode_batch_size) is not int or encode_batch_size < 1:
            raise ValueError('encode_batch_size must be a positive integer')
        self.rows = manifest['train']
        if not self.rows:
            raise ValueError('Empty training manifest')
        self.old_root, self.root = Path(old_root), Path(image_root).resolve(strict=True)
        if not self.old_root.is_absolute():
            raise ValueError('Original data_root must be absolute')
        held_out = {r['pixel_sha256'] for split in ('validation', 'calibration')
                    for r in manifest[split]}
        seen = set()
        self.ids = []
        for row in self.rows:
            if type(row['label']) is not int or row['label'] not in (0, 1):
                raise ValueError('Expected labels nature=0, ai=1')
            relative = Path(row['path']).relative_to(self.old_root)
            if '..' in relative.parts or relative.parts[-2] != ('ai' if row['label'] else 'nature'):
                raise ValueError('Invalid path or class/label mismatch')
            if row['pixel_sha256'] in held_out or row['pixel_sha256'] in seen:
                raise ValueError('Duplicate training content or development split overlap')
            seen.add(row['pixel_sha256'])
            self.ids.append(relative.as_posix())
        self.policy, self.device = policy, device
        self.batch_size = encode_batch_size
        self.encoder = encoder.to(device).requires_grad_(False).eval()
        self.shape = (len(self.rows), 768)
        self.dtype = np.dtype('float32')

    def __len__(self):
        return len(self.rows)

    @contextmanager
    def processed(self, index):
        row = self.rows[index]
        image_id = self.ids[index]
        # Shared data may use symlinks (e.g. GenImage train -> GenImage_downloads);
        # follow them and let the sha256 check below be the authoritative guard.
        path = (self.root / image_id).resolve(strict=True)
        try:
            with path.open('rb') as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
                if h.hexdigest() != row['sha256']:
                    raise ValueError('Source image hash mismatch')
                stream.seek(0)
                with warnings.catch_warnings():
                    warnings.simplefilter('error', Image.DecompressionBombWarning)
                    with Image.open(stream) as source:
                        if getattr(source, 'n_frames', 1) != 1:
                            raise ValueError('Multiframe images unsupported')
                        with source.convert('RGB') as rgb:
                            assigned = self.policy.select(image_id)
                            actual = assigned
                            reason = ''
                            if assigned.name == 'resolution' and (rgb.width < assigned.size[0] or rgb.height < assigned.size[1]) and self.policy.small_image_policy == 'clean_fallback':
                                actual = Corruption('clean')
                                reason = 'original dimension smaller than resolution target'
                            self.last_transform = dict(assigned_condition=assigned.name, executed_condition=actual.name,
                                fallback_reason=reason, width=rgb.width, height=rgb.height)
                            with actual.apply(rgb) as processed:
                                yield processed
        except Exception as exc:
            raise ValueError(f'Training image {image_id}: {exc}') from exc

    def tensor(self, index):
        with self.processed(index) as processed:
            return e0_tensor(processed)

    def __getitem__(self, key):
        import torch
        scalar = isinstance(key, (int, np.integer))
        indices = np.arange(len(self))[key]
        indices = np.atleast_1d(indices)
        if indices.ndim != 1:
            raise ValueError('Expected one-dimensional indices')
        result = []
        self.encoder.eval()
        for start in range(0, len(indices), self.batch_size):
            tensor = torch.stack([self.tensor(int(i)) for i in indices[start:start+self.batch_size]])
            with torch.no_grad():
                features = self.encoder.encode_image(tensor.to(self.device)).float()
            if features.shape != (len(tensor), 768) or not torch.isfinite(features).all():
                raise ValueError('Expected finite Nx768 CLIP features')
            result.append(features.cpu().numpy())
        array = np.concatenate(result) if result else np.empty((0, 768), np.float32)
        return array[0] if scalar else array


class MemoizedTrainingFeatures:
    """Exact in-RAM cache for a fixed-policy feature source.

    The augmentation policy is fixed per image across epochs, so recomputing the
    same frozen-CLIP features every epoch is unnecessary. This wrapper preserves
    the exact online result, stores no features on disk and keeps the original
    ``train_arrays`` interface. The first epoch fills the cache; later epochs and
    the epoch-end training metrics reuse it.
    """

    def __init__(self, source):
        if not hasattr(source, 'shape') or tuple(source.shape)[1] != 768:
            raise ValueError('Expected a feature source with shape (n, 768)')
        self.source = source
        self.shape = tuple(source.shape)
        self.dtype = np.dtype('float32')
        self.cache = np.empty(self.shape, np.float32)
        self.filled = np.zeros(self.shape[0], np.bool_)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        scalar = isinstance(key, (int, np.integer))
        indices = np.atleast_1d(np.arange(len(self))[key])
        if indices.ndim != 1:
            raise ValueError('Expected one-dimensional indices')
        missing = [int(i) for i in indices if not self.filled[i]]
        if missing:
            values = self.source[missing]
            if values.shape != (len(missing), 768) or values.dtype != np.float32:
                raise ValueError('Invalid cached feature batch')
            self.cache[missing] = values
            self.filled[missing] = True
        result = self.cache[indices]
        return result[0] if scalar else result

