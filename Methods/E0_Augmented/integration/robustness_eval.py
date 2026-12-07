"""Four-condition robustness evaluation: clean vs augmented E0 heads.

For every one of the eight test sources this extracts (once, resumable) the
corrupted-image CLIP features for jpeg/resolution/blur, reuses the cached clean
features, and evaluates BOTH the original clean E0 head and the augmented head
at threshold 0.5. It reports per-source Accuracy/AUROC/AP for each condition and
the clean->corruption drop, so robustness can be compared directly.
"""
import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .local_validation import Reference, read, relative, sha
from .online_training import e0_tensor
from .team_runtime import load_encoder, team_modules
from augmentation.pipeline import Corruption

CONDITIONS = {
    'jpeg': Corruption('jpeg', quality=65, subsampling=2),
    'resolution': Corruption('resolution', size=112, downsampling='bicubic',
                             upsampling='bicubic', restore_size=True),
    'blur': Corruption('blur', sigma=3),
}


def load_head(path):
    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return head.eval()


def extract(model, rows, image_root, data_root, corruption, device, batch_size, cache_path):
    """Encode corrupted images for one source; resumable via a committed .npy file."""
    if cache_path.is_file():
        return 0
    tmp = cache_path.with_suffix('.tmp.npy')
    arrays, batch = [], []
    fallbacks = 0
    for row in rows:
        rel = relative(row, data_root)
        path = (image_root / rel).resolve(strict=True)
        if sha(path) != row['sha256']:
            raise ValueError(f'Image hash mismatch: {rel}')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if getattr(image, 'n_frames', 1) != 1:
                    raise ValueError(f'Multiframe image: {rel}')
                rgb = image.convert('RGB')
                if corruption.name == 'resolution' and (rgb.width < 112 or rgb.height < 112):
                    # Too small to downscale to 112; same clean_fallback as training.
                    batch.append(e0_tensor(rgb))
                    fallbacks += 1
                else:
                    with corruption.apply(rgb) as processed:
                        batch.append(e0_tensor(processed))
        if len(batch) >= batch_size:
            with torch.no_grad():
                arrays.append(model.encode_image(torch.stack(batch).to(device)).float().cpu().numpy())
            batch = []
    if batch:
        with torch.no_grad():
            arrays.append(model.encode_image(torch.stack(batch).to(device)).float().cpu().numpy())
    result = np.concatenate(arrays) if arrays else np.empty((0, 768), np.float32)
    np.save(tmp, result)
    tmp.rename(cache_path)
    return fallbacks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True,
                        help='Original full_20261104_220415 directory')
    parser.add_argument('--checkpoint-aug', type=Path, required=True, help='Augmented best.pth')
    parser.add_argument('--checkpoint-clean', type=Path, required=True, help='Original E0 best.pth')
    parser.add_argument('--ufd-root', type=Path, required=True)
    parser.add_argument('--clip-weights', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, required=True, help='GenImage root on SuperPOD')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()

    ref = Reference(args.baseline)
    image_root = args.image_root.resolve(strict=True)
    data_root = Path(ref.config['data_root'])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)  # allow resume: corrupted features are reused
    feature_dir = out / 'corrupted_features'
    feature_dir.mkdir(parents=True, exist_ok=True)

    model = load_encoder(ref, args.ufd_root, args.clip_weights, args.device)
    head_clean = load_head(args.checkpoint_clean)
    head_aug = load_head(args.checkpoint_aug)

    sources = sorted(ref.tests)
    # Extraction (resumable): only jpeg/resolution/blur; clean is already cached.
    total_fallbacks = 0
    for name in sources:
        rows = ref.tests[name]
        for condition, corruption in CONDITIONS.items():
            cache = feature_dir / f'{name}__{condition}.npy'
            if cache.is_file():
                print(f'skip {name}/{condition}', flush=True)
                continue
            print(f'extract {name}/{condition} ({len(rows)} images)', flush=True)
            total_fallbacks += extract(model, rows, image_root, data_root, corruption,
                                       args.device, args.batch_size, cache)
    print(f'resolution small-image fallbacks (treated as clean): {total_fallbacks}', flush=True)

    records = []
    with team_modules(ref.root / 'code_snapshot', ['training']) as modules:
        infer = modules['training'].infer
        metrics = modules['training'].metrics
        for name in sources:
            rows = ref.tests[name]
            labels = np.array([row['label'] for row in rows], np.float32)
            clean_features = ref.features('test_' + name, list(range(len(rows))))
            for condition in ('clean',) + tuple(CONDITIONS):
                features = clean_features if condition == 'clean' else \
                    np.load(feature_dir / f'{name}__{condition}.npy')
                for model_name, head in (('clean', head_clean), ('aug', head_aug)):
                    scores, _ = infer(head, features, labels)
                    m = metrics(labels, scores, threshold=0.5)
                    records.append({'source': name, 'condition': condition, 'model': model_name,
                                    'accuracy': m['accuracy'], 'auroc': m['auroc'], 'ap': m['ap']})
            print(f'evaluated {name}', flush=True)

    # Aggregates: accuracy drop from clean, per model per condition.
    by = {(r['source'], r['condition'], r['model']): r for r in records}
    def mean_acc(condition, model):
        return sum(by[(s, condition, model)]['accuracy'] for s in sources) / len(sources)
    summary = {}
    for condition in ('clean', 'jpeg', 'resolution', 'blur'):
        summary[condition] = {model: {
            'avg8_accuracy': mean_acc(condition, model),
            'avg8_auroc': sum(by[(s, condition, model)]['auroc'] for s in sources) / len(sources),
            'avg8_ap': sum(by[(s, condition, model)]['ap'] for s in sources) / len(sources),
        } for model in ('clean', 'aug')}
    for condition in ('jpeg', 'resolution', 'blur'):
        clean = summary['clean']
        for model in ('clean', 'aug'):
            summary[condition][model]['accuracy_drop_vs_clean'] = \
                clean[model]['avg8_accuracy'] - summary[condition][model]['avg8_accuracy']

    with (out / 'robustness_summary.json').open('w') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (out / 'robustness_by_source.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'condition', 'model',
                                                    'accuracy', 'auroc', 'ap'])
        writer.writeheader()
        writer.writerows(records)

    print('\n=== avg8 accuracy (clean vs augmented) ===')
    print(f"{'condition':12s} {'clean':>9s} {'aug':>9s} {'clean drop':>10s} {'aug drop':>10s}")
    for condition in ('clean', 'jpeg', 'resolution', 'blur'):
        c = summary[condition]['clean']
        a = summary[condition]['aug']
        drop_c = c.get('accuracy_drop_vs_clean', 0.0)
        drop_a = a.get('accuracy_drop_vs_clean', 0.0)
        print(f"{condition:12s} {c['avg8_accuracy']:9.4f} {a['avg8_accuracy']:9.4f} "
              f"{drop_c:10.4f} {drop_a:10.4f}")
    print('\nJSON at', out / 'robustness_summary.json')


if __name__ == '__main__':
    main()
