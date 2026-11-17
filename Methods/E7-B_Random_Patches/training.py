"""Full-split training with sample-weighted gradient accumulation."""
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from common import save_json, sha
from reporting import write_csv

SEED = 42
EPOCHS = 50
MICROBATCH = 8
ACCUMULATE = 4
GROUP = MICROBATCH * ACCUMULATE
LR = 5e-4
WEIGHT_DECAY = .01
SAVE_EVERY = 500


class SplitData:
    def __init__(self, patches, labels, clip=None):
        if len(patches) != len(labels) or (clip is not None and len(clip) != len(labels)):
            raise ValueError('CLIP, local patches and labels must have the same number of rows.')
        self.inputs = (patches,) if clip is None else (patches, clip)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def batch(self, indices, device):
        return tuple(torch.from_numpy(np.array(a[indices], copy=True)).to(device)
                     for a in (*self.inputs, self.labels))


def train_group(model, optimizer, data, indices, device):
    """Sum per-image losses across microbatches and divide by the actual group size."""
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for start in range(0, len(indices), MICROBATCH):
        *inputs, y = data.batch(indices[start:start+MICROBATCH], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            logits = model(*inputs)
        loss_sum = F.binary_cross_entropy_with_logits(logits.float(), y, reduction='sum')
        (loss_sum / len(indices)).backward()
        total += loss_sum.detach()
    if not torch.isfinite(total):
        raise ValueError('Nonfinite training loss.')
    optimizer.step()
    return float(total.item())


def score(model, data, device):
    model.eval()
    total, parts = 0., []
    with torch.no_grad():
        for start in range(0, len(data), MICROBATCH):
            *inputs, y = data.batch(slice(start, start+MICROBATCH),device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                logits = model(*inputs)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits,y,reduction='sum')
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite validation or evaluation loss.')
            total += float(loss.item())
            parts.append(logits.double().sigmoid().cpu().numpy())
    return np.concatenate(parts), total / len(data)


def atomic_checkpoint(path, state):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    torch.save(state,temp)
    temp.replace(path)


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def rng_state(device):
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}


def restore_rng(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if device.type=='cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def fit(model, train, validation, out, context, device, epochs=EPOCHS):
    out = Path(out)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    last, best = out/'last.pth', out/'best.pth'
    cursor = {'epoch':0,'offset':0,'epoch_loss_sum':0.,'global_step':0,
              'history':[],'best_loss':float('inf'),'best_epoch':None}
    context = {**context,'epochs':epochs,'train_count':len(train),'validation_count':len(validation)}
    if last.exists():
        # The checkpoint is written by this run and may contain Python/NumPy RNG objects.
        state = torch.load(last,map_location='cpu',weights_only=False)
        if state['context'] != context:
            raise ValueError('Training inputs, weights, runtime or settings differ from the resume checkpoint.')
        model.load_state_dict(state['model'],strict=True)
        optimizer.load_state_dict(state['optimizer'])
        cursor = state['cursor']
        restore_rng(state['rng'],device)
    elif best.exists():
        raise ValueError('Found a best checkpoint without a matching resume checkpoint.')

    def save_last():
        atomic_checkpoint(last, {'context':context,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                                 'cursor':cursor,'rng':rng_state(device)})

    # Keep an initial resume point even when the first epoch exceeds one allocation.
    if not last.exists():
        save_last()
    for epoch in range(cursor['epoch'],epochs):
        order = np.random.default_rng(SEED+epoch).permutation(len(train))
        model.train()
        started = time.perf_counter()
        for start in range(cursor['offset'],len(train),GROUP):
            indices = order[start:start+GROUP]
            cursor['epoch_loss_sum'] += train_group(model,optimizer,train,indices,device)
            cursor['offset'] = start+len(indices)
            cursor['global_step'] += 1
            if cursor['global_step'] % SAVE_EVERY == 0:
                save_last()
                print(f'Epoch {epoch+1}/{epochs}: {cursor["offset"]}/{len(train)} images',flush=True)
        _, val_loss = score(model,validation,device)
        if val_loss < cursor['best_loss']:
            cursor['best_loss'],cursor['best_epoch'] = val_loss,epoch+1
            atomic_checkpoint(best, {'context':context,'model':model.state_dict(),'epoch':epoch+1,
                                     'validation_bce':val_loss})
        record = {'epoch':epoch+1,'train_loss':cursor['epoch_loss_sum']/len(train),
                  'validation_loss':val_loss,'optimizer_updates':(len(train)+GROUP-1)//GROUP,
                  'last_update_images':len(train)%GROUP or GROUP,
                  'elapsed_seconds_this_invocation':time.perf_counter()-started}
        cursor['history'].append(record)
        cursor.update(epoch=epoch+1,offset=0,epoch_loss_sum=0.)
        save_last()
        write_csv(out/'training_history.csv',cursor['history'])
        print(f'Epoch {epoch+1}/{epochs} validation BCE: {val_loss:.7f}',flush=True)
    checkpoint = torch.load(best,map_location='cpu',weights_only=True)
    if (checkpoint['context'] != context or checkpoint['epoch'] != cursor['best_epoch']
            or checkpoint['validation_bce'] != cursor['best_loss']):
        raise ValueError('Best checkpoint is inconsistent with training history.')
    write_csv(out/'training_history.csv',cursor['history'])
    save_json(out/'training_complete.json', {'status':'passed','context':context,'epochs':epochs,
              'best_epoch':cursor['best_epoch'],'validation_bce':cursor['best_loss'],
              'checkpoint_sha256':sha(best),'optimizer_updates':cursor['global_step']})
