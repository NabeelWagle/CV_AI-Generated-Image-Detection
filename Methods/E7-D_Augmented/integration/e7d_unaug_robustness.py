"""Four-condition robustness for the UN-AUGMENTED E7-D checkpoint (teammate).

Loads the teammate's verified best.pth (SHA256 63cd4026...) into the same
Fusion('E7-D'), recomputes CLIP features and DCT patches on the fly for the eight
clean test sources under clean/jpeg/resolution/blur, and reports per-source
Accuracy/AUROC/AP plus macro8. The clean-condition macro8 accuracy must reproduce
the published 0.8669 before the corruption results are interpreted.
"""
import argparse, csv, json, uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .local_validation import Reference, read, sha, identity, environment, relative
from .e7d_pairs import atomic, exclusive_lock
from .e7d_robustness import CONDITIONS, make_inputs, save_chunk, load_chunk
from .team_runtime import load_encoder, team_modules

UNAUG_CHECKPOINT_SHA256 = '63cd4026c4137a94e0b1ce6b654dfb638de4d0675dc823cbf8416496b29c328f'


def evaluate_chunk(records, source, condition, root, data_root, selector, encoder, model, device, batch_size):
    result = []
    pending = []

    def flush():
        if not pending:
            return
        tensors = torch.stack([p[1] for p in pending]).to(device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            features = encoder.encode_image(tensors.float()).float()
        patches = torch.from_numpy(np.stack([p[2] for p in pending])).to(device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(patches, features)
        scores = logits.float().double().sigmoid().cpu().numpy()
        if not np.isfinite(features.cpu().numpy()).all() or not np.isfinite(scores).all():
            raise ValueError('Nonfinite inference')
        for (entry, _, _), score in zip(pending, scores):
            entry.update(score_ai=float(score), prediction=int(float(score) >= .5))
        pending.clear()

    for row in records:
        rel = relative(row, data_root)
        entry = dict(source=source, relative_path=rel, image_id=source + '/val/' + rel.split('/val/', 1)[-1],
                     label=row['label'], sha256=row['sha256'], condition=condition,
                     parameters=CONDITIONS[condition].parameters(), status='ok', error='', score_ai=None, prediction=None)
        result.append(entry)
        try:
            raw = (root / rel).read_bytes()
            tensor, patch, audit = make_inputs(raw, row, CONDITIONS[condition], selector)
            entry.update(audit)
            pending.append((entry, tensor, patch))
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            entry.update(status='failed', error=str(exc))
        if len(pending) == batch_size:
            flush()
    flush()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'checkpoint', 'image-root', 'e7d-root', 'ufd-root', 'clip-weights', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--chunk-size', type=int, default=256)
    p.add_argument('--smoke-per-class', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.batch_size < 1 or a.chunk_size < 1 or (a.smoke_per_class is not None and a.smoke_per_class < 1):
        p.error('Positive bounds required')
    torch.set_num_threads(4); torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)

    if sha(a.checkpoint) != UNAUG_CHECKPOINT_SHA256:
        raise ValueError('Checkpoint is not the verified un-augmented E7-D (63cd4026...)')
    ref = Reference(a.baseline)
    out = a.output.resolve()
    for src in (a.baseline, a.image_root, a.e7d_root, a.ufd_root, a.clip_weights, a.checkpoint):
        if out.is_relative_to(src.resolve()) or src.resolve().is_relative_to(out):
            raise ValueError('Output overlaps input')
    groups = ref.tests
    if a.smoke_per_class:
        groups = {s: [r for y in (0, 1) for r in [v for v in rows if v['label'] == y][:a.smoke_per_class]] for s, rows in groups.items()}

    stable_runtime = {k: v for k, v in environment().items() if k != 'platform'}
    context = dict(protocol='e7d-unaug-robustness-v1', checkpoint_sha256=sha(a.checkpoint),
                   manifest_sha256=ref.binding['manifest_sha256'], test_manifest_sha256=sha(ref.root / 'test_manifest.json'),
                   clip_sha256=sha(a.clip_weights), groups_sha256=identity(groups),
                   runtime=stable_runtime, device=str(device), batch_size=a.batch_size, chunk_size=a.chunk_size,
                   smoke_per_class=a.smoke_per_class, conditions={n: c.parameters() for n, c in CONDITIONS.items()},
                   small_image_policy='clean_fallback', threshold=.5, comparison='>=',
                   e7d_code={n: sha(a.e7d_root / n) for n in ('model.py', 'patches.py', 'training.py', 'metrics.py', 'srm_filter_kernel.py', 'common.py')},
                   script_sha256=sha(__file__),
                   support_sha256={n: sha(Path(__file__).with_name(n)) for n in ('online_training.py', 'clip_parity.py', 'local_validation.py', 'team_runtime.py', 'e7d_pairs.py', 'e7d_robustness.py')},
                   features_saved=False, augmented_images_saved=False)
    signature = identity(context)
    if a.resume:
        if read(out / 'run.json') != context:
            raise ValueError('Evaluation identity changed')
    else:
        out.mkdir(parents=True, exist_ok=False)
        atomic(out / 'run.json', context)
    atomic(out / ('runtime_' + uuid.uuid4().hex + '.json'), environment())

    with exclusive_lock(out), team_modules(a.e7d_root, ['model', 'patches', 'metrics']) as modules:
        try:
            encoder = load_encoder(ref, a.ufd_root, a.clip_weights, device)
            weights = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
            model = modules['model'].Fusion('E7-D')
            model.load_state_dict(weights['model'], strict=True)
            model = model.eval().requires_grad_(False).to(device)
            tables, all_errors, fallbacks = [], 0, 0
            for source, rows in groups.items():
                by_condition = {}
                for condition in CONDITIONS:
                    folder = out / source / condition; folder.mkdir(parents=True, exist_ok=True); predictions = []
                    for start in range(0, len(rows), a.chunk_size):
                        records = rows[start:start + a.chunk_size]; path = folder / f'{start:09d}.json'
                        if path.exists() and path.with_name(path.name + '.sha256.json').exists():
                            pred = load_chunk(path, signature, records)
                        else:
                            pred = evaluate_chunk(records, source, condition, a.image_root, Path(ref.config['data_root']),
                                                  modules['patches'].select_patches, encoder, model, device, a.batch_size)
                            save_chunk(path, dict(signature=signature, rows_sha256=identity(records), predictions=pred))
                        predictions.extend(pred); print(source, condition, min(start + a.chunk_size, len(rows)), len(rows), flush=True)
                    with (folder / 'predictions.csv').open('w', newline='') as f:
                        fields = sorted({k for r in predictions for k in r})
                        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
                        w.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in predictions)
                    by_condition[condition] = predictions
                    all_errors += sum(r['status'] != 'ok' for r in predictions); fallbacks += sum(bool(r.get('fallback_reason')) for r in predictions)
                clean = {r['image_id']: r for r in by_condition['clean'] if r['status'] == 'ok'}
                for condition, pred in by_condition.items():
                    valid = [r for r in pred if r['status'] == 'ok' and r['image_id'] in clean]
                    if {r['label'] for r in valid} != {0, 1}:
                        raise ValueError('Both classes required for matched metrics')
                    y = np.array([r['label'] for r in valid]); scores = np.array([r['score_ai'] for r in valid])
                    base = np.array([clean[r['image_id']]['score_ai'] for r in valid])
                    current = modules['metrics'].metrics(y, scores, .5); original = modules['metrics'].metrics(y, base, .5)
                    tables.append(dict(source=source, condition=condition, n_attempted=len(rows), n_valid=len(valid),
                                       n_errors=sum(r['status'] != 'ok' for r in pred), n_fallbacks=sum(bool(r.get('fallback_reason')) for r in pred),
                                       accuracy=current['accuracy'], auroc=current['auroc'], ap=current['ap'],
                                       paired_clean_accuracy=original['accuracy'], accuracy_drop=original['accuracy'] - current['accuracy']))
            with (out / 'metrics_by_source.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(tables[0])); w.writeheader(); w.writerows(tables)
            summary = {condition: {k: float(np.mean([r[k] for r in tables if r['condition'] == condition]))
                       for k in ('accuracy', 'auroc', 'ap', 'accuracy_drop')} for condition in CONDITIONS}
            clean_acc = summary['clean']['accuracy']
            print(f'\nCLEAN macro8 accuracy = {clean_acc:.6f} (expected 0.866892 for the un-augmented E7-D)', flush=True)
            atomic(out / 'summary.json', dict(macro8=summary, failures=all_errors, resolution_fallbacks=fallbacks,
                                              threshold=.5, smoke_per_class=a.smoke_per_class, clean_macro8_accuracy=clean_acc))
            atomic(out / 'completed.json', dict(status='passed', signature=signature, summary_sha256=sha(out / 'summary.json'),
                                                metrics_sha256=sha(out / 'metrics_by_source.csv')))
        except BaseException as exc:
            atomic(out / 'failure.json', dict(type=type(exc).__name__, error=str(exc))); raise


if __name__ == '__main__':
    main()
