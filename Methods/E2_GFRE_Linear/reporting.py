"""English-only tables, figures and experiment report. Paths remain verbatim."""
import csv
from pathlib import Path

import numpy as np

from common import SOURCES, read_json, save_json, sha


def write_csv(path, rows):
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        raise ValueError('Cannot write an empty CSV.')
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def loss_plot(path, history, ylabel):
    plt = pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, label in [('train_loss', 'Training'), ('validation_loss', 'Validation')]:
        ax.plot([r['epoch'] for r in history], [r[key] for r in history], label=label)
    ax.set(xlabel='Epoch', ylabel=ylabel, title='Training and validation loss')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_seed(c, protocol, seed, out, test_rows, context):
    import torch
    from data import inspect_cache, mapped_image
    from training import infer, load_detector, metrics
    from common import environment, identity
    out = Path(out)
    b = Path(c['baseline_dir'])
    calibration = read_json(out / 'threshold.json')
    if (sha(out / 'best.pth') != calibration['checkpoint_sha256']
            or context['manifest_sha256'] != calibration['manifest_sha256']
            or sha(b / 'features/calibration/index.json') != calibration['calibration_cache_sha256']):
        raise ValueError('Model or calibration inputs changed after locking.')
    examples = read_json(b / 'example_manifest.json')
    model, saved = load_detector(out / 'best.pth', c['device'])
    if saved['seed'] != seed or saved['protocol_sha256'] != identity(protocol):
        raise ValueError('Wrong model for this experiment or seed.')
    threshold = calibration['threshold']
    table, errors, total = [], [], 0
    pred_path = out / 'predictions.csv'
    temp = pred_path.with_name('predictions.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = None
        for source in SOURCES:
            rows = test_rows[source]
            x, y = inspect_cache(b, f'test_{source}', rows, load=True)
            p, _ = infer(model, x, y)
            for start in range(0, len(rows), 1024):
                block = [prediction_row(source, r, score, threshold)
                         for r, score in zip(rows[start:start+1024], p[start:start+1024])]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(block[0]))
                    writer.writeheader()
                writer.writerows(block)
                total += len(block)
                for row in block:
                    if not row['default_correct'] and len(errors) < 8:
                        errors.append(row)
            for name, value in [('default', .5), ('calibrated', threshold)]:
                table.append({'source': source, 'threshold_type': name, 'threshold': value,
                              **metrics(y, p, value)})
            source_plots(out, source, rows, y, p, threshold, examples[source],
                         image_map=lambda path: mapped_image(c, path))
            del x
            print(f'Evaluated {protocol["experiment"]} seed={seed} {source}: {len(rows)} images', flush=True)
    temp.replace(pred_path)
    write_csv(out / 'metrics_by_source.csv', table)
    summary = {}
    for mode in ('default', 'calibrated'):
        group = [r for r in table if r['threshold_type'] == mode]
        summary[mode] = {key: {'avg8': sum(r[key] for r in group)/8,
                               'unseen7': sum(r[key] for r in group if r['source'] != 'SD_v1.4')/7,
                               'sd14': next(r[key] for r in group if r['source'] == 'SD_v1.4')}
                         for key in ('accuracy', 'auroc', 'ap')}
    save_json(out / 'summary.json', summary)
    training = read_json(out / 'training_complete.json')
    method = ('Raw frozen CLIP features' if not protocol['residual'] else
              'Element-wise absolute residuals from a frozen feature autoencoder trained only on training fake features')
    lines = [f'# {protocol["experiment"]}: {protocol["name"]}', '', '## Method', '',
             f'{method}; {protocol["kind"]} classifier; seed={seed}.',
             'Frozen CLIP ViT-L/14, unchanged whole-image bicubic resize to 224x224, raw float32 cache; no augmentation.',
             'Classifier: AdamW, learning rate 0.0001, weight decay 0, batch 256, maximum 50 epochs.',
             'Within-run checkpoint selection uses SD v1.4 validation BCE only, not unseen-source performance.',
             f'Completed epochs: {training["epochs_completed"]}; best epoch: {training["best_epoch"]}; '
             f'stop reason: {training["stop_reason"]}.',
             'AE/MLP widths are project choices, not a verified exact reproduction of the GFRE paper.', '',
             '## Results', '', '| Source | Threshold type | Accuracy | Precision | Recall | F1 | AUROC | AP |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in table:
        lines.append(f'| {row["source"]} | {row["threshold_type"]} | ' +
                     ' | '.join(f'{row[k]:.4f}' for k in ('accuracy', 'precision', 'recall', 'f1', 'auroc', 'ap')) + ' |')
    lines += ['', '## Summary', '', f'Primary threshold: 0.5; comparison threshold: {threshold:.8g}.']
    for mode, values in summary.items():
        lines.append(f'- {mode}: average-eight accuracy={values["accuracy"]["avg8"]:.4f}; '
                     f'unseen-seven accuracy={values["accuracy"]["unseen7"]:.4f}; '
                     f'SD v1.4 accuracy={values["accuracy"]["sd14"]:.4f}.')
    lines += ['', '## Actual error examples at the primary threshold', '']
    for row in errors:
        lines.append(f'- {row["source"]}: `{row["image_path"]}`; true={row["true_class"]}, '
                     f'prediction={row["default_prediction"]}, P(AI)={row["p_ai"]:.5f}.')
    if not errors:
        lines.append('No classification errors were observed in this evaluation.')
    lines += ['', '## Interpretation and limitations', '',
              '- Uncalibrated model probabilities; decision threshold selection does not calibrate probabilities.',
              '- E3 is the prespecified primary method. All fixed seeds and methods must be reported.',
              '- Source validation improvement does not imply cross-generator improvement.',
              '- Previously inspected test results make this an exploratory follow-up, not an independent confirmation.',
              '- First-round E0 has only seed 42 and used CPU training; new training may use CUDA.',
              '- Different classifier architectures imply different initialization and optimization behavior.',
              '- Cached feature reuse does not measure CLIP extraction throughput or image-to-label end-to-end speed.',
              '- Augmentation and image-perturbation robustness remain separate future work.', '']
    (out / 'experiment_report.md').write_text('\n'.join(lines), encoding='utf-8')
    save_json(out / 'environment_evaluate.json', environment())
    artifacts = sorted((out / 'plots').glob('*.png')) + sorted((out / 'panels').glob('*.png'))
    artifacts += [out / name for name in ('experiment_report.md', 'training_history.csv', 'training_curves.png')]
    if protocol['residual']:
        artifacts += [out / name for name in ('ae_training_history.csv', 'ae_training_curves.png')]
    save_json(out / 'completed.json', {'status': 'passed', 'experiment': protocol['experiment'], 'seed': seed,
              'test_images': total, 'example_panels': 8, 'predictions_sha256': sha(pred_path),
              'checkpoint_sha256': sha(out / 'best.pth'), 'context': context,
              'metrics_sha256': sha(out / 'metrics_by_source.csv'),
              'summary_sha256': sha(out / 'summary.json'),
              'threshold_sha256': sha(out / 'threshold.json'),
              'artifacts_sha256': {str(p.relative_to(out)): sha(p) for p in artifacts},
              'prediction_identity_sha256': identity([(s, r['path'], r['label'])
                                                       for s in SOURCES for r in test_rows[s]])})


def choose_examples(tests, seed=42):
    import random
    rng = random.Random(seed)
    return {source: [r for label in (0, 1) for r in rng.sample(
        [v for v in tests[source] if v['label'] == label], min(3, sum(v['label'] == label for v in tests[source])))]
        for source in SOURCES}


def prediction_row(source, row, p, threshold):
    p = float(p)
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Invalid prediction probability.')
    default, calibrated = int(p >= .5), int(p >= threshold)
    name = lambda label: 'AI-Generated' if label else 'Real'
    return dict(source=source, image_path=row['path'], true_label=row['label'], true_class=name(row['label']),
                p_ai=p, p_real=1-p, default_threshold=.5, default_prediction=name(default),
                default_confidence=p if default else 1-p, default_correct=int(default == row['label']),
                calibrated_threshold=threshold, calibrated_prediction=name(calibrated),
                calibrated_confidence=p if calibrated else 1-p, calibrated_correct=int(calibrated == row['label']))


def source_plots(out, source, rows, y, p, threshold, examples, image_map=lambda p: p):
    from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
    from data import rgb_input
    plt = pyplot()
    plots = out / 'plots'
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate', title='ROC curve')
    precision, recall, _ = precision_recall_curve(y, p)
    axes[1].plot(recall, precision)
    axes[1].set(xlabel='Recall', ylabel='Precision', title='Precision-recall curve')
    for label, name in [(0, 'Real'), (1, 'AI-Generated')]:
        axes[2].hist(p[y == label], bins=np.linspace(0, 1, 31), alpha=.5, density=True, label=name)
    axes[2].set(xlabel='AI probability', ylabel='Density', title='Score distribution')
    axes[2].legend()
    fig.suptitle(source)
    fig.tight_layout()
    fig.savefig(plots / f'{source}_curves.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, value, name in zip(axes, [.5, threshold], ['Default threshold', 'SD v1.4 calibrated threshold']):
        matrix = confusion_matrix(y, p >= value, labels=[0, 1])
        ax.imshow(matrix, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Real', 'AI'], yticklabels=['Real', 'AI'],
               xlabel='Predicted class', ylabel='True class', title=f'{name}\n{value:.6g}')
    fig.suptitle(source)
    fig.tight_layout()
    fig.savefig(plots / f'{source}_confusion.png', dpi=150)
    plt.close(fig)
    lookup = {r['path']: float(score) for r, score in zip(rows, p)}
    fig, axes = plt.subplots(2, 3, figsize=(12, 10))
    for ax, row in zip(axes.flat, examples):
        value = lookup[row['path']]
        pred = prediction_row(source, row, value, threshold)
        ax.imshow(rgb_input(image_map(row['path'])))
        ax.axis('off')
        ax.set_title(f'True: {pred["true_class"]} | P(AI): {value:.3f}\n'
                     f'Default: {pred["default_prediction"]}, conf={pred["default_confidence"]:.3f}, '
                     f'{"correct" if pred["default_correct"] else "wrong"}\n'
                     f'Calibrated: {pred["calibrated_prediction"]}, conf={pred["calibrated_confidence"]:.3f}, '
                     f'{"correct" if pred["calibrated_correct"] else "wrong"}', fontsize=8)
    for ax in list(axes.flat)[len(examples):]:
        ax.axis('off')
    fig.suptitle(f'{source}: fixed prediction examples', fontsize=14)
    fig.text(.5, .025, 'Uncalibrated model probabilities. Decision calibration does not calibrate probabilities.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.03, right=.97, top=.85, bottom=.08, hspace=.48, wspace=.12)
    directory = out / 'panels'
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f'{source}.png', dpi=140)
    plt.close(fig)

