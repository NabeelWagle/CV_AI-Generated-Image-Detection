"""Fixed feature autoencoder and matched classifier heads."""
import torch
from torch import nn

from common import tensor_hash


def autoencoder():
    model = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                          nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 768))
    initialize(model)
    return model


def classifier(kind):
    if kind == 'linear':
        model = nn.Sequential(nn.Linear(768, 1))
    elif kind == 'mlp':
        model = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 64),
                              nn.ReLU(), nn.Linear(64, 1))
    else:
        raise ValueError('Unknown classifier architecture.')
    initialize(model)
    return model


def initialize(model):
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for i, layer in enumerate(layers):
        if i < len(layers) - 1:
            nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
        else:
            nn.init.normal_(layer.weight, mean=0, std=.02)
        nn.init.zeros_(layer.bias)


class Detector(nn.Module):
    def __init__(self, kind, ae=None):
        super().__init__()
        self.head = classifier(kind)
        self.ae = ae
        if ae is not None:
            ae.zero_grad(set_to_none=True)
            ae.requires_grad_(False).eval()

    def forward(self, x):
        if self.ae is not None:
            with torch.no_grad():
                x = (x - self.ae(x)).abs()
        return self.head(x).flatten()


def checkpoint_model(kind, head_state, ae_state):
    ae = autoencoder() if ae_state is not None else None
    if ae is not None:
        ae.load_state_dict(ae_state)
    model = Detector(kind, ae)
    model.head.load_state_dict(head_state)
    return model


def frozen_hash(model):
    return None if model.ae is None else tensor_hash(model.ae.state_dict())
