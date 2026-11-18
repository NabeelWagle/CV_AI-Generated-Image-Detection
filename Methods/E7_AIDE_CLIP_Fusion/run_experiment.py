"""E7 full preprocessing, H800 training, independent calibration and E0 comparison."""
import argparse
import fcntl
import importlib.metadata
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from common import SOURCES, environment, identity, read_json, save_json, sha
from data import inspect_cache, mapped_image
from metrics import metrics, select_threshold
from patches import load_patches, prepare_split
from reporting import prediction_row, source_plots, write_csv
from result_checks import inspect_seed

ROOT = Path(__file__).resolve().parent
TRAIN_COUNT = 291508


def check_inputs(base):
    expected = read_json(ROOT/'expected_baseline.json')['files']
    for name, digest in expected.items():
        if sha(base/name) != digest:
            raise ValueError(f'Unexpected first-round file: {name}')
    dev = read_json(base/'manifest.json')
    tests = read_json(base/'test_manifest.json')['rows']
    if len(dev['train']) != TRAIN_COUNT or set(tests) != set(SOURCES):
        raise ValueError('Expected the complete first-round training and eight-source test splits.')
    rows = {k: dev[k] for k in ('train','validation','calibration')}
    rows.update({f'test_{s}': tests[s] for s in SOURCES})
    return expected, rows


def image_paths(base, images, rows):
    root = Path(read_json(base/'config.json')['data_root'])
    return [images/Path(row['path']).relative_to(root) for row in rows]


def patch_index_hashes(out, rows):
    return {k:sha(out/'patch_cache'/k/'index.json') for k in rows}


def prepare(base, images, out, rows, binding, workers):
    patch_runtime = {k:importlib.metadata.version(k) for k in ('numpy','scipy','Pillow')}
    context = {'binding_sha256':identity(binding),'runtime':patch_runtime}
    saved = out/'patch_context.json'
    if saved.exists() and read_json(saved) != context:
        raise ValueError('Patch preprocessing environment changed since cache creation.')
    save_json(saved,context)
    for split, group in rows.items():
        inspect_cache(base,split,group)
        prepare_split(out/'patch_cache'/split,group,image_paths(base,images,group),context,workers)
    save_json(out/'prepared.json',{'status':'passed','patch_indexes':patch_index_hashes(out,rows)})


def load_split(base, out, rows, split):
    from training import SplitData
    group = rows[split]
    clip, labels = inspect_cache(base,split,group,load=True)
    patches = load_patches(out/'patch_cache'/split,group,read_json(out/'patch_context.json'))
    return SplitData(clip,patches,labels)


def gpu_device():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use a single BF16-capable GPU allocation for E7.')
    torch.set_num_threads(4)
    return torch.device('cuda:0')


def train(base,out,rows,binding,weights):
    import torch
    import torchvision
    from model import initialize, weight_identity
    from training import EPOCHS, fit, seed_all
    if weights is None:
        raise ValueError('--resnet-weights is required for training.')
    digest = weight_identity(weights)
    complete = out/'training_complete.json'
    if complete.exists():
        ready = read_json(complete)
        if (ready['epochs']!=EPOCHS or ready['context']['resnet_weights_sha256']!=digest
                or ready['checkpoint_sha256']!=sha(out/'best.pth')
                or ready['context']['prepared_sha256']!=sha(out/'prepared.json')):
            raise ValueError('Completed training artifacts do not match E7 inputs.')
        print('Verified completed 50-epoch training.',flush=True)
        return
    device = gpu_device()
    seed_all()
    model = initialize(weights)
    context = {'binding_sha256':identity(binding),'prepared_sha256':sha(out/'prepared.json'),
               'resnet_weights_sha256':digest,'torch':str(torch.__version__),
               'torchvision':str(torchvision.__version__),'cuda':torch.version.cuda,
               'gpu':torch.cuda.get_device_name(device)}
    fit(model,load_split(base,out,rows,'train'),load_split(base,out,rows,'validation'),
        out,context,device)


def selected_model(out,binding):
    import torch
    from model import Fusion
    from training import EPOCHS
    device = gpu_device()
    complete = read_json(out/'training_complete.json')
    if (complete['status']!='passed' or complete['epochs']!=EPOCHS
            or complete['checkpoint_sha256']!=sha(out/'best.pth')
            or complete['context']['binding_sha256']!=identity(binding)
            or complete['context']['prepared_sha256']!=sha(out/'prepared.json')):
        raise ValueError('E7 training must complete 50 epochs before calibration and test evaluation.')
    state = torch.load(out/'best.pth',map_location='cpu',weights_only=True)
    if state['context'] != complete['context'] or state['epoch'] != complete['best_epoch']:
        raise ValueError('Selected checkpoint differs from the completion record.')
    model = Fusion()
    model.load_state_dict(state['model'],strict=True)
    return model.to(device),device


def calibration_lock(out):
    return {name:sha(out/name) for name in ('best.pth','training_complete.json','prepared.json',
                                            'threshold.json','calibration_predictions.csv')}


def calibrate(base,out,rows,binding):
    from training import score
    lock = out/'calibration_lock.json'
    if lock.exists():
        if read_json(lock)!=calibration_lock(out):
            raise ValueError('Locked calibration artifacts changed.')
        print('Verified completed calibration.',flush=True)
        return
    model,device = selected_model(out,binding)
    data = load_split(base,out,rows,'calibration')
    p,loss = score(model,data,device)
    threshold = select_threshold(data.labels,p)
    save_json(out/'threshold.json',{'threshold':threshold,'comparison':'>=','criterion':'accuracy',
              'source':'independent SD_v1.4 calibration split','checkpoint_sha256':sha(out/'best.pth'),
              'manifest_sha256':binding['baseline']['manifest.json'],
              'calibration_cache_sha256':binding['baseline']['features/calibration/index.json'],
              'calibration_accuracy':float(np.mean((p>=threshold)==data.labels)),
              'calibration_bce':loss,'note':'Decision threshold selection is not probability calibration.'})
    write_csv(out/'calibration_predictions.csv',({'image_path':r['path'],'true_label':r['label'],'p_ai':float(v)}
                                                 for r,v in zip(rows['calibration'],p)))
    save_json(lock,calibration_lock(out))
    print(f'E7 threshold locked: {threshold:.9g}',flush=True)


def evaluate(base,images,out,rows,binding):
    from comparison import read_csv, recall_at_fpr, require_alignment, summary_for, write_comparisons
    from training import score
    from sklearn.metrics import roc_auc_score
    if read_json(out/'calibration_lock.json')!=calibration_lock(out):
        raise ValueError('Complete and lock calibration before test evaluation.')
    destination = out/'results'
    if destination.exists():
        inspect_seed(destination,'E7',42)
        print('Verified completed E7 evaluation.',flush=True)
        return
    model,device = selected_model(out,binding)
    original, fingerprint = inspect_seed(base,'E0',42)
    ordered = [(s,r['path'],r['label']) for s in SOURCES for r in rows[f'test_{s}']]
    if identity(ordered)!=fingerprint:
        raise ValueError('E0 predictions use a different test manifest.')
    examples = read_json(base/'example_manifest.json')
    image_config = {'baseline_dir':str(base),'image_root':str(images)}
    for source in SOURCES:
        for example in examples[source]:
            if sha(mapped_image(image_config,example['path']))!=example['sha256']:
                raise ValueError('Fixed example image does not match the first round.')
    e0_rows = read_csv(base/'predictions.csv')
    threshold = read_json(out/'threshold.json')['threshold']
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.evaluation-',dir=out) as temp:
        result = Path(temp)/'results'
        result.mkdir()
        table,predictions,diagnostics = [],[],[]
        cursor = 0
        for source in SOURCES:
            split = f'test_{source}'
            group = rows[split]
            data = load_split(base,out,rows,split)
            p,_ = score(model,data,device)
            y = data.labels
            references = e0_rows[cursor:cursor+len(group)]
            require_alignment(group,references,source)
            p0 = np.array([float(r['p_ai']) for r in references])
            for mode,t in [('default',.5),('calibrated',threshold)]:
                table.append({'source':source,'threshold_type':mode,'threshold':t,**metrics(y,p,t)})
            for method,scores in [('E0',p0),('E7',p)]:
                diagnostics.append({'experiment':method,'source':source,
                                    'auroc':float(roc_auc_score(y,scores)),**recall_at_fpr(y,scores)})
            predictions.extend(prediction_row(source,r,v,threshold) for r,v in zip(group,p))
            source_plots(result,source,group,y,p,threshold,examples[source],
                         image_map=lambda path: mapped_image(image_config,path))
            cursor += len(group)
            print(f'E7 {source}: evaluated {len(group)} images',flush=True)
        if cursor != len(e0_rows):
            raise ValueError('E0 prediction count differs from the test manifest.')
        for name in ('threshold.json','calibration_predictions.csv','training_history.csv',
                     'training_complete.json','calibration_lock.json'):
            shutil.copy2(out/name,result/name)
        save_json(result/'config.json',{**image_config,'training_run':str(out),'seed':42})
        save_json(result/'identity.json',binding)
        save_json(result/'environment_evaluate.json',environment())
        write_csv(result/'predictions.csv',predictions)
        write_csv(result/'metrics_by_source.csv',table)
        save_json(result/'summary.json',summary_for(table))
        e7 = [{**r,'false_positive_rate':r['FP']/(r['FP']+r['TN'])} for r in table]
        roc_summary = write_comparisons(result,original,e7,diagnostics)
        write_report(result,roc_summary,diagnostics,threshold)
        save_json(result/'evaluation_timing.json',{'elapsed_seconds':time.perf_counter()-started})
        if read_json(out/'calibration_lock.json') != calibration_lock(out):
            raise ValueError('Calibration or classifier changed during evaluation.')
        artifacts = {p.relative_to(result).as_posix():sha(p) for p in sorted(result.rglob('*')) if p.is_file()}
        save_json(result/'completed.json',{'status':'passed','experiment':'E7','seed':42,
                  'test_images':len(predictions),'example_panels':8,'predictions_sha256':artifacts['predictions.csv'],
                  'metrics_sha256':artifacts['metrics_by_source.csv'],'summary_sha256':artifacts['summary.json'],
                  'threshold_sha256':artifacts['threshold.json'],'prediction_identity_sha256':fingerprint,
                  'artifacts_sha256':artifacts})
        inspect_seed(result,'E7',42)
        result.rename(destination)
    print(f'Completed E7 evaluation: {destination}',flush=True)


def write_report(out,summary,diagnostics,threshold):
    train = read_json(out/'training_complete.json')
    lines = ['# E0 and E7 full-data comparison','',
             'E7 concatenates 768 frozen CLIP features and 2048 AIDE-style local features. '
             'Two local ResNet-50 encoders and Linear(2816,1) train for 50 epochs.', '',
             f'Best epoch: {train["best_epoch"]}. Validation BCE: {train["validation_bce"]:.6f}. '
             f'The E7 independent calibration threshold is {threshold:.10g}.', '',
             'The ROC threshold maximizes attainable AI recall at real FPR at most 0.05. '
             'Group scores average source-level values. Sigmoid scores are uncalibrated.', '',
             '| Experiment | Group | AUROC | AI recall at FPR ≤ 5% | Actual real FPR |',
             '|---|---|---:|---:|---:|']
    for r in summary + [{**r,'group':'ADM'} for r in diagnostics if r['source']=='ADM']:
        lines.append(f'| {r["experiment"]} | {r["group"]} | {r["auroc"]:.4f} | '
                     f'{r["ai_recall_at_5pct_fpr"]:.4f} | {r["actual_real_fpr"]:.4f} |')
    lines += ['', 'The paired results measure the overall E7 change on the previously examined test images.', '']
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['prepare','train','calibrate','evaluate'])
    for arg in ('e0','image-root','output'):
        parser.add_argument('--'+arg,required=True,type=Path)
    parser.add_argument('--resnet-weights',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    base,images,out = (p.expanduser().resolve() for p in (args.e0,args.image_root,args.output))
    if args.workers<1 or not images.is_dir() or any(out.is_relative_to(p) for p in (base,images)):
        raise ValueError('Use an existing image directory, a positive worker count and an output outside the inputs.')
    expected,rows = check_inputs(base)
    binding = {'experiment':'E7','e0':str(base),'image_root':str(images),'baseline':expected,
               'code':{p.name:sha(p) for p in sorted(ROOT.glob('*.py'))}}
    if args.stage=='prepare':
        out.mkdir(parents=True,exist_ok=True)
    with (out/'.stage.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config = out/'run_identity.json'
        if config.exists():
            if read_json(config)!=binding:
                raise ValueError('Output directory belongs to different inputs or code.')
        else:
            if args.stage!='prepare' or any(p.name!='.stage.lock' for p in out.iterdir()):
                raise ValueError('Run prepare in a new output directory first.')
            save_json(config,binding)
        if args.stage=='prepare':
            prepare(base,images,out,rows,binding,args.workers)
            return
        if read_json(out/'prepared.json')['patch_indexes']!=patch_index_hashes(out,rows):
            raise ValueError('Prepared patch indexes changed.')
        if args.stage=='train':
            train(base,out,rows,binding,args.resnet_weights)
        elif args.stage=='calibrate':
            calibrate(base,out,rows,binding)
        else:
            evaluate(base,images,out,rows,binding)


if __name__=='__main__':
    main()
