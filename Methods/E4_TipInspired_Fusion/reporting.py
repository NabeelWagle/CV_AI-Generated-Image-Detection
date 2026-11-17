"""First-round CSV schema and plot layouts, unchanged."""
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
