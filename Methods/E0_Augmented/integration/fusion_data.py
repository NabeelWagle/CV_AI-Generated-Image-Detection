"""One authenticated decode and one perturbation feed both E7 branches."""
import hashlib
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from .online_training import OnlineTrainingFeatures, e0_tensor


class OnlineFusionData(OnlineTrainingFeatures):
    def __init__(self, *args, select_patches, **kwargs):
        super().__init__(*args, **kwargs)
        self.select_patches = select_patches
        self.labels = np.array([r['label'] for r in self.rows], np.float32)
        self.last_audit = []

    def pair(self, index):
        with self.processed(index) as rgb:
            # Both branches consume this single object, before their own preprocessing.
            tensor = e0_tensor(rgb)
            pixels = np.asarray(rgb, np.uint8).copy()
            patches, coordinates = self.select_patches(pixels)
            if patches.shape != (4,3,32,32) or patches.dtype != np.uint8:
                raise ValueError('Expected four RGB uint8 patches')
            if coordinates.shape != (4,2):
                raise ValueError('Invalid patch coordinates')
            c = self.policy.select(self.ids[index])
            audit = dict(relative_path=self.ids[index], label=self.rows[index]['label'],
                         source_sha256=self.rows[index]['sha256'], condition=c.name,
                         parameters=c.parameters(), coordinates=coordinates.tolist(),
                         augmented_rgb_sha256=hashlib.sha256(str(rgb.size).encode()+pixels.tobytes()).hexdigest())
            return tensor, patches.copy(), audit

    def batch(self, indices, device):
        import torch
        selected = np.atleast_1d(np.arange(len(self))[indices])
        clips, patches, audits = [], [], []
        self.encoder.eval()
        for start in range(0,len(selected),self.batch_size):
            pairs = [self.pair(int(i)) for i in selected[start:start+self.batch_size]]
            x = torch.stack([p[0] for p in pairs]).to(self.device)
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                f = self.encoder.encode_image(x.float()).float()
            if f.shape != (len(pairs),768) or not torch.isfinite(f).all():
                raise ValueError('Invalid frozen CLIP features')
            clips.append(f.to(device));patches.extend(p[1] for p in pairs);audits.extend(p[2] for p in pairs)
        self.last_audit = audits  # bounded to the current microbatch, not a full-data cache
        return (torch.cat(clips),torch.from_numpy(np.stack(patches)).to(device),
                torch.from_numpy(self.labels[selected]).to(device))
