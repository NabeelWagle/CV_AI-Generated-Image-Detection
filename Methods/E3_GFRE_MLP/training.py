"""Two-stage training with exact epoch-boundary recovery and frozen reconstruction."""
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import environment, identity, read_json, save_json, save_torch, seed_all, sha, tensor_hash
from models import Detector, autoencoder, frozen_hash


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def rng_state(generator):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'shuffle': generator.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, generator):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    generator.set_state(state['shuffle'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def infer(model, x, y, batch=1024, reconstruction=False):
    device = next(model.parameters()).device
    model.eval()
    total, result = 0., []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            a = torch.from_numpy(x[start:start+batch]).to(device)
            output = model(a)
            if reconstruction:
                loss = F.l1_loss(output, a, reduction='sum') / a.shape[1]
            else:
                target = torch.from_numpy(y[start:start+batch]).to(device)
                loss = F.binary_cross_entropy_with_logits(output, target, reduction='sum')
                result.append(output.sigmoid().cpu().numpy())
            if not torch.isfinite(loss) or not torch.isfinite(output).all():
                raise ValueError('Nonfinite model inference.')
            total += float(loss)
    return (None if reconstruction else np.concatenate(result)), total / len(x)


def fit(model, tx, ty, vx, vy, out, protocol, seed, context, device,
        reconstruction=False, stop_after=None):
    """stop_after is only used by recovery tests; production always runs to its fixed limit."""
    from reporting import loss_plot, write_csv
    out = Path(out)
    settings = protocol['ae' if reconstruction else 'classifier']
    prefix = 'ae_' if reconstruction else ''
    last_path, best_path = out / f'{prefix}last.pth', out / f'{prefix}best.pth'
    history_name = 'ae_training_history.csv' if reconstruction else 'training_history.csv'
    plot_name = 'ae_training_curves.png' if reconstruction else 'training_curves.png'
    complete_path = out / f'{prefix}training_complete.json'
    model.to(device)
    save_json(out / ('environment_ae_train.json' if reconstruction else 'environment_train.json'), environment())
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer_class = torch.optim.Adam if reconstruction else torch.optim.AdamW
    optimizer = optimizer_class(parameters, lr=settings['learning_rate'], weight_decay=0,
                                betas=(.9, .999), eps=1e-8)
    generator = torch.Generator().manual_seed(seed)
    model_initial = tensor_hash(model.state_dict())
    frozen_before = None if reconstruction else frozen_hash(model)
    metadata = {'stage': 'ae' if reconstruction else 'classifier', 'experiment': protocol['experiment'],
                'seed': seed, 'kind': protocol['kind'], 'residual': protocol['residual'],
                'protocol_sha256': identity(protocol)}
    runtime = {'torch': torch.__version__, 'device': str(device), 'threads': torch.get_num_threads(),
               'gpu': torch.cuda.get_device_name() if str(device).startswith('cuda') else None}
    history, first, minimum, patience_best, stale = [], 1, float('inf'), float('inf'), 0
    best_state = cpu_state(model)
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        if saved['context'] != context or saved['metadata'] != metadata or saved['runtime'] != runtime:
            raise ValueError('Resume identity or runtime differs; restore the original run environment.')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history, first = saved['history'], saved['epoch'] + 1
        minimum, patience_best, stale = saved['minimum'], saved['patience_best'], saved['stale']
        best_state, model_initial = saved['best_state'], saved['model_initial']
        restore_rng(saved['rng'], generator)
    elif complete_path.exists():
        raise ValueError('Completed training lacks its recovery checkpoint.')
    started = time.perf_counter()
    invocation_epochs = 0
    for epoch in range(first, settings['max_epochs'] + 1):
        if stale >= settings['patience']:
            break
        model.train()
        if not reconstruction and model.ae is not None:
            model.ae.eval()
        order = torch.randperm(len(tx), generator=generator).numpy()
        total, steps = 0., 0
        for start in range(0, len(order), settings['batch_size']):
            ids = order[start:start+settings['batch_size']]
            a = torch.from_numpy(tx[ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(a)
            loss = (F.l1_loss(output, a) if reconstruction else
                    F.binary_cross_entropy_with_logits(output, torch.from_numpy(ty[ids]).to(device)))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                raise ValueError('Missing or nonfinite trainable gradient.')
            if not reconstruction and model.ae is not None and any(p.grad is not None for p in model.ae.parameters()):
                raise ValueError('Frozen autoencoder received classifier gradients.')
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            steps += 1
        vp, val_loss = infer(model, vx, vy, reconstruction=reconstruction)
        record = {'epoch': epoch, 'steps': steps, 'train_loss': total / len(tx), 'validation_loss': val_loss}
        if not reconstruction:
            tp, _ = infer(model, tx, ty)
            for label, target, p in [('train', ty, tp), ('validation', vy, vp)]:
                values = metrics(target, p)
                record.update({f'{label}_{k}': values[k] for k in ('accuracy', 'auroc', 'ap')})
        history.append(record)
        if val_loss < minimum:
            minimum, best_state = val_loss, cpu_state(model)
        if val_loss < patience_best - settings['min_delta']:
            patience_best, stale = val_loss, 0
        else:
            stale += 1
        saved = dict(context=context, metadata=metadata, runtime=runtime, model=cpu_state(model),
                     optimizer=optimizer.state_dict(), epoch=epoch, history=history,
                     minimum=minimum, patience_best=patience_best, stale=stale,
                     best_state=best_state, model_initial=model_initial, rng=rng_state(generator))
        save_torch(last_path, saved)
        save_torch(best_path, {**metadata, 'context': context, 'state': best_state})
        write_csv(out / history_name, history)
        invocation_epochs += 1
        print(f'{metadata["stage"]} seed={seed} epoch={epoch} train_loss={record["train_loss"]:.6f} '
              f'validation_loss={val_loss:.6f} stale={stale}', flush=True)
        if stop_after is not None and invocation_epochs >= stop_after:
            return None
    if not history:
        raise ValueError('Training produced no complete epoch.')
    # last.pth is authoritative if a job died between the checkpoint and CSV commits.
    save_torch(best_path, {**metadata, 'context': context, 'state': best_state})
    write_csv(out / history_name, history)
    loss_plot(out / plot_name, history, 'Mean L1 reconstruction loss' if reconstruction else 'Mean BCE loss')
    if tensor_hash(model.state_dict()) == model_initial:
        raise ValueError('Trainable model did not update.')
    if not reconstruction and frozen_hash(model) != frozen_before:
        raise ValueError('Autoencoder changed during classifier training.')
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        sample = torch.from_numpy(vx[:32]).to(device)
        before = model(sample).detach().clone()
        loaded = torch.load(best_path, map_location='cpu', weights_only=True)
        model.load_state_dict(loaded['state'])
        after = model(sample)
    if not torch.allclose(before, after, atol=1e-6, rtol=1e-6):
        raise ValueError('Checkpoint reload inference mismatch.')
    complete = {'context': context, 'epochs_completed': history[-1]['epoch'],
                'best_epoch': min(history, key=lambda r: r['validation_loss'])['epoch'],
                'stop_reason': 'early_stopping' if stale >= settings['patience'] else 'maximum_epochs',
                'trainable_parameters': sum(p.numel() for p in parameters), 'head_updated': True,
                'checkpoint_reload_passed': True, 'checkpoint_sha256': sha(best_path),
                'model_state_sha256': tensor_hash(best_state), 'device': str(device),
                'frozen_ae_unchanged': True if not reconstruction else None,
                'elapsed_seconds_this_invocation': time.perf_counter() - started}
    save_json(complete_path, complete)
    save_json(out / ('ae_training_timing.json' if reconstruction else 'training_timing.json'),
              {'elapsed_seconds_this_invocation': complete['elapsed_seconds_this_invocation']})
    return complete


def load_detector(path, device):
    p = torch.load(path, map_location='cpu', weights_only=True)
    ae = autoencoder() if p['residual'] else None
    model = Detector(p['kind'], ae)
    model.load_state_dict(p['state'])
    return model.to(device).eval(), p


def train_seed(c, protocol, seed, directory, context, tx, ty, vx, vy):
    out = Path(directory)
    device = torch.device(c['device'])
    seed_all(seed)
    ae = None
    ae_identity = None
    if protocol['residual']:
        ae = autoencoder()
        ae_context = {**context, 'input': 'training_fake_only', 'seed': seed}
        done = out / 'ae_training_complete.json'
        if not done.exists():
            fit(ae, tx[ty == 1], None, vx[vy == 1], None, out, protocol, seed,
                ae_context, device, reconstruction=True)
        complete = read_json(done)
        if complete['context'] != ae_context or sha(out / 'ae_best.pth') != complete['checkpoint_sha256']:
            raise ValueError('Frozen autoencoder identity changed.')
        saved = torch.load(out / 'ae_best.pth', map_location='cpu', weights_only=True)
        ae.load_state_dict(saved['state'])
        ae.requires_grad_(False).eval()
        ae_identity = tensor_hash(ae.state_dict())
    # Reset after AE work so E1/E3 have matching classifier initialization and shuffling.
    seed_all(seed)
    model = Detector(protocol['kind'], ae)
    head_context = {**context, 'ae_state_sha256': ae_identity, 'seed': seed}
    done = out / 'training_complete.json'
    if done.exists():
        complete = read_json(done)
        if complete['context'] != head_context or sha(out / 'best.pth') != complete['checkpoint_sha256']:
            raise ValueError('Completed classifier identity changed.')
        return
    fit(model, tx, ty, vx, vy, out, protocol, seed, head_context, device)


def calibrate(c, protocol, seed, out, x, y, context):
    from reporting import write_csv
    out = Path(out)
    complete = read_json(out / 'training_complete.json')
    if sha(out / 'best.pth') != complete['checkpoint_sha256']:
        raise ValueError('Classifier changed before calibration.')
    model, _ = load_detector(out / 'best.pth', c['device'])
    p, _ = infer(model, x, y)
    threshold = select_threshold(y, p)
    b = Path(c['baseline_dir'])
    save_json(out / 'threshold.json', {'threshold': threshold, 'comparison': '>=', 'criterion': 'accuracy',
              'source': 'independent SD_v1.4 calibration split',
              'checkpoint_sha256': sha(out / 'best.pth'), 'manifest_sha256': context['manifest_sha256'],
              'calibration_cache_sha256': sha(b / 'features/calibration/index.json'),
              'ae_state_sha256': complete['context']['ae_state_sha256'],
              'calibration_accuracy': metrics(y, p, threshold)['accuracy'],
              'note': 'Decision threshold selection is not probability calibration.'})
    rows = read_json(b / 'manifest.json')['calibration']
    write_csv(out / 'calibration_predictions.csv',
              ({'image_path': r['path'], 'true_label': r['label'], 'p_ai': float(v)} for r, v in zip(rows, p)))


def metrics(y, probability, threshold=.5):
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                                f1_score, precision_score, recall_score, roc_auc_score)
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), n_real=int(sum(y == 0)), n_fake=int(sum(y == 1)),
                correct=int(sum(pred == y)), accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                auroc=float(roc_auc_score(y, probability)), ap=float(average_precision_score(y, probability)),
                TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
                notes='Precision denominator is zero; recorded as 0.' if not tp + fp else '')


def select_threshold(y, scores):
    """O(n log n) exact accuracy search, grouping ties and including endpoints."""
    import itertools
    pairs = sorted(zip(scores.tolist(), y.tolist()), reverse=True)
    correct = int(sum(y == 0))
    candidates = [(correct, float(np.nextafter(float(max(scores)), np.inf)))]
    for score, group in itertools.groupby(pairs, key=lambda p: p[0]):
        correct += sum(1 if label else -1 for _, label in group)
        candidates.append((correct, float(score)))
    candidates.append((int(sum((scores >= .5) == y)), .5))
    _, threshold = max(candidates, key=lambda p: (p[0], -abs(p[1] - .5), -p[1]))
    return threshold

