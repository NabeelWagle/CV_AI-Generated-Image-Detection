"""CPU-only linear probe, exact epoch-boundary resume, independent calibration."""
from pathlib import Path
import random

import numpy as np

from cache import load_cache
from common import read_json, save_json, save_torch, seed_all, sha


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


def infer(head, x, y, batch=1024):
    import torch
    head.eval()
    scores, total = [], 0.
    with torch.no_grad():
        for start in range(0, len(y), batch):
            logits = head(torch.from_numpy(x[start:start+batch])).flatten()
            target = torch.from_numpy(y[start:start+batch])
            total += float(torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='sum'))
            scores.append(logits.sigmoid().numpy())
    p = np.concatenate(scores)
    if not np.isfinite(p).all() or not np.isfinite(total):
        raise ValueError('Nonfinite validation/prediction output.')
    return p, total / len(y)


def train_arrays(c, out, train_x, train_y, val_x, val_y, context):
    import torch
    from reporting import write_csv, training_plot
    out = Path(out)
    seed_all(c['seed'])
    torch.set_num_threads(c['cpu_threads'])
    head = torch.nn.Linear(768, 1)
    torch.nn.init.normal_(head.weight, mean=0, std=.02)
    torch.nn.init.zeros_(head.bias)
    initial = {k: v.clone() for k, v in head.state_dict().items()}
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0, betas=(.9, .999))
    generator = torch.Generator().manual_seed(42)
    history, first_epoch, minimum, patience_best, stale = [], 1, float('inf'), float('inf'), 0
    state_path = out / 'last.pth'
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['context'] != context:
            raise ValueError('Training resume cache/config identity mismatch.')
        if state['torch_version'] != torch.__version__:
            raise ValueError('PyTorch version changed since checkpoint creation; restore the original environment.')
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        generator.set_state(state['shuffle_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        history, first_epoch = state['history'], state['epoch'] + 1
        minimum, patience_best, stale = state['minimum'], state['patience_best'], state['stale']
        initial = state['initial']
        # last.pth is authoritative: recover best after an interrupted multi-file commit.
        save_torch(out / 'best.pth', state['best_head'])
    best_head = {k: v.clone() for k, v in head.state_dict().items()}
    if state_path.exists():
        best_head = state['best_head']
    batch = c['head_batch_size']
    for epoch in range(first_epoch, c['max_epochs'] + 1):
        if stale >= c['patience']:
            break
        head.train()
        order = torch.randperm(len(train_y), generator=generator).numpy()
        total, steps = 0., 0
        for start in range(0, len(order), batch):
            ids = order[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            logits = head(torch.from_numpy(train_x[ids])).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(train_y[ids]))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()):
                raise ValueError('Missing or nonfinite classifier gradient.')
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            steps += 1
        train_p, _ = infer(head, train_x, train_y)
        val_p, val_loss = infer(head, val_x, val_y)
        record = {'epoch': epoch, 'steps': steps, 'train_loss': total/len(train_y), 'validation_loss': val_loss}
        for prefix, y, p in [('train', train_y, train_p), ('validation', val_y, val_p)]:
            values = metrics(y, p)
            record.update({f'{prefix}_{key}': values[key] for key in ['accuracy', 'auroc', 'ap']})
        history.append(record)
        if val_loss < minimum:
            minimum = val_loss
            best_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if val_loss < patience_best - c['min_delta']:
            patience_best, stale = val_loss, 0
        else:
            stale += 1
        state = dict(context=context, torch_version=torch.__version__, head=head.state_dict(), best_head=best_head, optimizer=optimizer.state_dict(),
                     epoch=epoch, minimum=minimum, patience_best=patience_best, stale=stale, history=history,
                     initial=initial, torch_rng=torch.get_rng_state(), shuffle_rng=generator.get_state(),
                     numpy_rng=np.random.get_state(), python_rng=random.getstate())
        save_torch(state_path, state)
        save_torch(out / 'best.pth', best_head)
        write_csv(out / 'training_history.csv', history)
        print(f'Epoch {epoch}: train_loss={record["train_loss"]:.6f} validation_loss={val_loss:.6f} stale={stale}', flush=True)
    if not history:
        raise ValueError('No completed training epoch.')
    if not any(not torch.equal(initial[k], head.state_dict()[k]) for k in initial):
        raise ValueError('Classifier weights did not update.')
    head.load_state_dict(best_head)
    with torch.no_grad():
        before = head(torch.from_numpy(val_x[:32])).clone()
    restored = torch.nn.Linear(768, 1)
    restored.load_state_dict(torch.load(out / 'best.pth', weights_only=True))
    with torch.no_grad():
        after = restored(torch.from_numpy(val_x[:32]))
    if not torch.allclose(before, after, atol=1e-5, rtol=1e-5):
        raise ValueError('Best checkpoint reload consistency failed.')
    training_plot(out, history)
    save_json(out / 'training_complete.json', {'context': context, 'epochs_completed': history[-1]['epoch'],
              'best_epoch': min(history, key=lambda r: r['validation_loss'])['epoch'],
              'stop_reason': 'early_stopping' if stale >= c['patience'] else 'maximum_epochs',
              'trainable_parameters': 769, 'head_updated': True, 'checkpoint_reload_passed': True,
              'checkpoint_sha256': sha(out / 'best.pth'), 'device': 'cpu'})


def train(c, out):
    import time
    started = time.perf_counter()
    manifest = read_json(out / 'manifest.json')
    tx, ty = load_cache(out / 'features/train', manifest['train'])
    vx, vy = load_cache(out / 'features/validation', manifest['validation'])
    context = {'manifest': sha(out / 'manifest.json'),
               'train_cache': sha(out / 'features/train/index.json'),
               'validation_cache': sha(out / 'features/validation/index.json')}
    train_arrays(c, out, tx, ty, vx, vy, context)
    save_json(out / 'training_timing.json', {'elapsed_seconds_this_invocation': time.perf_counter() - started})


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


def calibrate(c, out):
    import torch
    from reporting import write_csv
    complete = read_json(out / 'training_complete.json')
    if sha(out / 'best.pth') != complete['checkpoint_sha256']:
        raise ValueError('Best checkpoint changed after training.')
    rows = read_json(out / 'manifest.json')['calibration']
    x, y = load_cache(out / 'features/calibration', rows)
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(out / 'best.pth', weights_only=True))
    scores, _ = infer(head, x, y)
    threshold = select_threshold(y, scores)
    save_json(out / 'threshold.json', {'threshold': threshold, 'comparison': '>=', 'criterion': 'accuracy',
              'source': 'independent SD_v1.4 calibration split', 'checkpoint_sha256': sha(out / 'best.pth'),
              'manifest_sha256': sha(out / 'manifest.json'), 'calibration_cache_sha256': sha(out / 'features/calibration/index.json'),
              'calibration_accuracy': metrics(y, scores, threshold)['accuracy'],
              'note': 'Decision threshold selection is not probability calibration.'})
    write_csv(out / 'calibration_predictions.csv',
              ({'image_path': r['path'], 'true_label': r['label'], 'p_ai': float(p)} for r, p in zip(rows, scores)))
