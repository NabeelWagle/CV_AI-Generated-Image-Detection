"""Apply an E0 head to the original clean test feature caches and report metrics.

Reads the cached clean CLIP features for all eight test sources (bound to the same
frozen CLIP as the original E0), applies a trained ``Linear(768,1)`` head, and
computes per-source Accuracy/AUROC/AP at threshold 0.5 plus the avg8 / unseen7 /
SD_v1.4 aggregates. No image decoding or feature re-extraction happens here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .local_validation import Reference, read, relative
from .team_runtime import team_modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True,
                        help='Original full_20261104_220415 directory')
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='best.pth (a Linear(768,1) state_dict)')
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    args = parser.parse_args()

    ref = Reference(args.baseline)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    head = torch.nn.Linear(768, 1)
    head.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    head.eval()

    data_root = Path(ref.config['data_root'])
    source = ref.root / 'code_snapshot'
    table = []
    with team_modules(source, ['training']) as modules:
        infer = modules['training'].infer
        metrics = modules['training'].metrics
        with (out / 'test_predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['source', 'relative_path', 'label', 'score_ai', 'prediction'])
            for name in sorted(ref.tests):
                rows = ref.tests[name]
                features = ref.features('test_' + name, list(range(len(rows))))
                labels = np.array([row['label'] for row in rows], np.float32)
                scores, _ = infer(head, features, labels)
                result = metrics(labels, scores, threshold=0.5)
                table.append({'source': name, 'n': result['n'],
                              'accuracy': result['accuracy'], 'auroc': result['auroc'],
                              'ap': result['ap']})
                for row, score in zip(rows, scores):
                    writer.writerow([name, relative(row, data_root), int(row['label']),
                                     float(score), int(float(score) >= 0.5)])
                print(f"{name}: accuracy={result['accuracy']:.4f} "
                      f"auroc={result['auroc']:.4f} ap={result['ap']:.4f}", flush=True)

    summary = {'default': {}}
    for key in ('accuracy', 'auroc', 'ap'):
        values = {row['source']: row[key] for row in table}
        summary['default'][key] = {
            'avg8': sum(values.values()) / len(values),
            'unseen7': sum(value for name, value in values.items() if name != 'SD_v1.4') / 7,
            'sd14': values['SD_v1.4'],
        }

    with (out / 'summary.json').open('w') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (out / 'metrics_by_source.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['source', 'n', 'accuracy', 'auroc', 'ap'])
        writer.writeheader()
        writer.writerows(table)

    print('\n' + json.dumps(summary, indent=2))
    original_summary = ref.root / 'summary.json'
    if original_summary.is_file():
        original = read(original_summary)
        print('\n=== vs original E0 (default threshold) ===')
        for key in ('accuracy', 'auroc', 'ap'):
            print(f"{key:10s} new={summary['default'][key]['avg8']:.4f} "
                  f"orig={original['default'][key]['avg8']:.4f}")


if __name__ == '__main__':
    main()
