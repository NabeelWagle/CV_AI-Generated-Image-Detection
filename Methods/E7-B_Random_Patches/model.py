"""Local ResNet-50 variants with a single linear head."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50

from common import sha
from srm_filter_kernel import all_normalized_hpf_list

WEIGHT_SHA256 = '0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'


def weight_identity(path):
    digest = sha(Path(path))
    if digest != WEIGHT_SHA256:
        raise ValueError('ResNet-50 weight checksum differs from official ImageNet-1K V1 (0676ba61).')
    return digest


def srm_filters():
    kernels = [np.pad(k, 1) if k.shape == (3,3) else k for k in all_normalized_hpf_list]
    return torch.from_numpy(np.stack(kernels)).unsqueeze(1).repeat(1,3,1,1)


def encoder(state, use_srm):
    net = resnet50(weights=None)
    if state is not None:
        net.load_state_dict(state, strict=True)
    if use_srm:
        rgb_weight = net.conv1.weight.detach()
        stem = nn.Conv2d(30, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            stem.weight.copy_((rgb_weight.sum(dim=1, keepdim=True)/30).expand_as(stem.weight))
        net.conv1 = stem
    net.fc = nn.Identity()
    return net


class Fusion(nn.Module):
    def __init__(self, variant, state=None):
        super().__init__()
        self.variant = variant
        use_srm = variant != 'E7-C'
        if variant == 'E7-D':
            self.shared = encoder(state, use_srm)
        else:
            self.high = encoder(state, use_srm)
            self.low = encoder(state, use_srm)
        self.linear = nn.Linear(2048 if variant == 'E7-A' else 2816, 1)
        nn.init.normal_(self.linear.weight, 0, .02)
        nn.init.zeros_(self.linear.bias)
        self.register_buffer('srm', srm_filters() if use_srm else None)
        self.register_buffer('mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std', torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def local(self, patches, network):
        batch, count = patches.shape[:2]
        with torch.autocast(device_type=patches.device.type, enabled=False):
            pixels = F.interpolate(patches.reshape(-1,3,32,32).float()/255, (256,256),
                                   mode='bilinear', align_corners=False, antialias=True)
            normalized = (pixels-self.mean)/self.std
            inputs = normalized if self.srm is None else F.conv2d(normalized, self.srm, padding=2)
        return network(inputs).reshape(batch,count,2048).mean(dim=1)

    def forward(self, patches, clip=None):
        if self.variant == 'E7-D':
            local = self.local(patches, self.shared)
        else:
            high = self.local(patches[:, :2], self.high)
            low = self.local(patches[:, 2:], self.low)
            local = (high + low) * .5
        features = local if self.variant == 'E7-A' else torch.cat((clip.detach(),local),dim=1)
        return self.linear(features).flatten()


def initialize(path, variant):
    weight_identity(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Nonfinite pretrained weights.')
    return Fusion(variant, state)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def full_e7_parameter_count():
    # E7-B has the same architecture as E7. A meta model avoids allocating weights.
    with torch.device('meta'):
        return parameter_count(Fusion('E7-B'))
