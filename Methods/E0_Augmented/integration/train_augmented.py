"""Isolated E0/E7 online training runner. Explicit config, preflight, resume."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np

from .local_validation import Reference, read, sha, identity, environment, relative
from .clip_parity import selection_records
from .online_training import MemoizedTrainingFeatures, OnlineTrainingFeatures, TrainingPolicy
from .fusion_data import OnlineFusionData
from .team_runtime import team_modules, load_encoder

REPO=Path(__file__).resolve().parents[1]

# Values fixed by the original full-data E0 experiment (full_20261104_220415).
E0_PROTOCOL=dict(seed=42,feature_dim=768,threshold=.5,head_batch_size=256,
                  max_epochs=50,patience=5,min_delta=1e-4,cpu_threads=4)


def atomic(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def validate_reference_protocol(ref):
    """Fail if the read-only E0 baseline config was edited or is another protocol."""
    mismatches={key:(ref.config.get(key),expected) for key,expected in E0_PROTOCOL.items()
                if ref.config.get(key)!=expected}
    if mismatches:
        raise ValueError('E0 baseline config differs from the audited protocol: '+repr(mismatches))
    return sha(ref.root/'config.json')


def disjoint_output(out,inputs):
    out=Path(out).resolve()
    for src in inputs:
        src=Path(src).resolve()
        if out.is_relative_to(src) or src.is_relative_to(out):raise ValueError('Output overlaps input: '+str(src))


def selected_manifest(ref,selection=None):
    if selection:
        records=selection_records(ref,selection)
        result={split:[ref.rows(split)[r['cache_row']] for r in records if r['split']==split]
                for split in ('train','validation')}
    else:result={s:ref.dev[s] for s in ('train','validation')}
    if any(not result[s] or {r['label'] for r in result[s]}!={0,1} for s in result):
        raise ValueError('Both classes required in each development split')
    forbidden={r['pixel_sha256'] for rows in ref.tests.values() for r in rows}
    forbidden.update(r['pixel_sha256'] for r in ref.dev['calibration'])
    train={r['pixel_sha256'] for r in result['train']};val={r['pixel_sha256'] for r in result['validation']}
    if train&val or (train|val)&forbidden:raise ValueError('Split content leakage')
    for rows in result.values():
        if len({r['pixel_sha256'] for r in rows})!=len(rows):raise ValueError('Duplicate development content')
    return {**result,'calibration':ref.dev['calibration']}


@contextmanager
def run_directory(out,context,resume):
    out=Path(out)
    if resume:
        if not out.is_dir() or read(out/'run.json')!=context:raise ValueError('Resume identity mismatch')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic(out/'run.json',context)
    lock=out/'.writer.lock'
    with lock.open('x') as f:f.write(f'pid={os.getpid()} slurm={os.getenv("SLURM_JOB_ID","")}\n')
    try:yield
    finally:lock.unlink()


def validate_config(c):
    if c['model'] not in ('E0','E7') or c['mode'] not in ('pilot','full'):raise ValueError('Invalid experiment')
    if c['device'] not in ('cpu','mps','cuda'):raise ValueError('Invalid device')
    if c['mode']=='full' and (c.get('selection') or c['device']!='cuda'):raise ValueError('Full requires full manifests and CUDA')
    if c['mode']=='pilot' and not c.get('selection'):raise ValueError('Pilot requires audited selection')
    if c.get('checkpoint_every_updates',0)<1:raise ValueError('Positive checkpoint interval required')
    if c['seed']!=42 or c['encode_batch_size']<1:raise ValueError('Expected seed42 and positive batch')
    if c.get('training_feature_cache','none') not in ('none','memory'):raise ValueError('Invalid training_feature_cache')
    if c['mode']=='full' and c.get('training_feature_cache','none')=='none':
        print('WARNING: full mode without training_feature_cache=memory will re-encode all training images every epoch.',file=sys.stderr)
    if c['mode']=='pilot' and not 1<=c['pilot_epochs']<=3:raise ValueError('Pilot limited to 1..3 epochs')
    TrainingPolicy(c['choices'],seed=c['seed'],small_image_policy=c.get('small_image_policy','fail'))
    for name in ['baseline','image_root','ufd_root','clip_weights','output','parity_summary']:
        if not Path(c[name]).is_absolute() or 'REPLACE' in c[name]:raise ValueError('Set absolute path: '+name)
    if c['model']=='E7':
        for name in ['e7_root','resnet_weights']:
            if not Path(c[name]).is_absolute() or 'REPLACE' in c[name]:raise ValueError('Set absolute path: '+name)


def preflight(data,validation,out):
    failed=False;done=0;assigned=Counter();executed=Counter();fallbacks=0
    total=len(data)+len(validation)
    print(f'Preflight started: {total} rows (train={len(data)}, validation={len(validation)})',flush=True)
    with (out/'input_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split','relative_path','label','source_sha256','condition','parameters','status','error','assigned_condition','executed_condition','fallback_reason','width','height']);w.writeheader()
        for split,source in [('train',data),('validation',validation)]:
            for i,row in enumerate(source.rows):
                c=source.policy.select(source.ids[i]);entry=dict(split=split,relative_path=source.ids[i],label=row['label'],
                    source_sha256=row['sha256'],condition=c.name,parameters=json.dumps(c.parameters(),sort_keys=True),status='ok',error='')
                try:
                    with source.processed(i) as image:
                        if image.mode!='RGB':raise ValueError('Not RGB')
                        entry.update(source.last_transform)
                except (ValueError,OSError) as exc:entry.update(status='failed',error=str(exc));failed=True
                w.writerow(entry)
                assigned[entry.get('assigned_condition',c.name)]+=1
                executed[entry.get('executed_condition',c.name)]+=1
                fallbacks+=bool(entry.get('fallback_reason'))
                done+=1
                if done%10000==0:print(f'Preflight progress: {done}/{total}',flush=True)
    if failed:raise ValueError('Input preflight failed; inspect input_audit.csv, no training started')
    print(f'Preflight complete: {done} rows, fallbacks={fallbacks}',flush=True)
    return dict(status='passed',train=len(data),validation=len(validation),rows=done,
                assigned_conditions=dict(sorted(assigned.items())),
                executed_conditions=dict(sorted(executed.items())),small_image_fallbacks=fallbacks)


def preflight_complete(out,data,validation):
    """True only when a previous invocation completed the same audited CSV."""
    saved=out/'preflight.json';audit=out/'input_audit.csv'
    if not saved.is_file() or not audit.is_file():return False
    value=read(saved)
    return (value.get('status')=='passed' and value.get('train')==len(data)
            and value.get('validation')==len(validation)
            and value.get('input_audit_sha256')==sha(audit))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();c=read(a.config);validate_config(c)
    import torch
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ref=Reference(c['baseline']);manifest=selected_manifest(ref,c.get('selection'))
    reference_config_sha256=validate_reference_protocol(ref) if c['model']=='E0' else None
    gate=read(c['parity_summary'])
    if gate.get('status')!='passed' or gate.get('n',0)<2 or gate.get('clip_sha256')!=ref.binding['clip_sha256'] or gate.get('manifest_sha256')!=sha(ref.root/'manifest.json'):
        raise ValueError('Matching real CLIP parity gate required')
    if c['device']=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA allocation required')
    policy=TrainingPolicy(c['choices'],42,small_image_policy=c.get('small_image_policy','fail'));out=Path(c['output']).resolve()
    source=ref.root/'code_snapshot' if c['model']=='E0' else Path(c['e7_root']).resolve()
    protected=[ref.root,Path(c['image_root']),Path(c['ufd_root']),Path(c['clip_weights']),source,a.config,Path(c['parity_summary'])]
    if c.get('selection'):protected.append(Path(c['selection']))
    if c['model']=='E7':protected.append(Path(c['resnet_weights']))
    disjoint_output(out,protected)
    code={str(f.relative_to(REPO)):sha(f) for folder in ('integration','augmentation') for f in sorted((REPO/folder).glob('*.py'))}
    runtime=environment();runtime.update(backend=c['device'],gpu=torch.cuda.get_device_name(0) if c['device']=='cuda' else None)
    # MPS availability, kernel string and GPU device name are environment-level
    # and can differ across nodes; keep them out of resume identity.
    runtime.pop('mps_available',None)
    runtime.pop('platform',None)
    runtime.pop('gpu',None)
    context=dict(config=c,policy=policy.metadata(),manifest_sha256=sha(ref.root/'manifest.json'),
        test_manifest_sha256=sha(ref.root/'test_manifest.json'),selection_sha256=sha(c['selection']) if c.get('selection') else None,
        rows_sha256={s:identity(manifest[s]) for s in ('train','validation')},code=code,
        reference_code={f.name:sha(f) for f in sorted(source.glob('*.py'))},runtime=runtime,
        parity_summary_sha256=sha(c['parity_summary']),clip_sha256=sha(c['clip_weights']),
        reference_config_sha256=reference_config_sha256,
        ufd_source={n:sha(Path(c['ufd_root'])/n) for n in ref.binding['ufd_files']},
        resnet_sha256=sha(c['resnet_weights']) if c['model']=='E7' else None,
        primary_threshold=.5,comparison='>=',training_features_saved=False,
        training_feature_cache=c.get('training_feature_cache','none'))
    # JSON roundtrip makes saved/load comparison stable.
    context=json.loads(json.dumps(context))
    started=time.monotonic()
    with run_directory(out,context,a.resume):
        try:
            encoder=load_encoder(ref,c['ufd_root'],c['clip_weights'],c['device'])
            clean=TrainingPolicy([dict(probability=1.,corruption=dict(name='clean'))],42)
            kwargs=dict(old_root=ref.config['data_root'],image_root=c['image_root'],encoder=encoder,
                        device=c['device'],encode_batch_size=c['encode_batch_size'])
            train=OnlineTrainingFeatures(manifest,policy=policy,**kwargs)
            val_manifest=dict(train=manifest['validation'],validation=manifest['train'],calibration=manifest['calibration'])
            validation=OnlineTrainingFeatures(val_manifest,policy=clean,**kwargs)
            if a.resume and preflight_complete(out,train,validation):
                print('Preflight audit already complete; skipping',flush=True)
            else:
                summary=preflight(train,validation,out)
                summary['input_audit_sha256']=sha(out/'input_audit.csv')
                atomic(out/'preflight.json',summary)
            if a.preflight_only:return
            if c['model']=='E0':
                for name,digest in ref.binding['code'].items():
                    if sha(source/name)!=digest:raise ValueError('E0 snapshot changed')
                # Exact verified clean caches; no clean validation CLIP work needed.
                lookup={r['path']:i for i,r in enumerate(ref.dev['validation'])}
                vx=ref.features('validation',[lookup[r['path']] for r in manifest['validation']])
                vy=np.array([r['label'] for r in manifest['validation']],np.float32)
                ty=np.array([r['label'] for r in manifest['train']],np.float32)
                cfg=dict(ref.config)
                if c['mode']=='pilot':cfg['max_epochs']=c['pilot_epochs']
                train_x=train
                if c.get('training_feature_cache','none')=='memory':
                    train_x=MemoizedTrainingFeatures(train)
                    print(f'Using in-RAM fixed-augmentation feature cache: {train_x.shape}',flush=True)
                with team_modules(source,['training']) as modules:
                    modules['training'].train_arrays(cfg,out,train_x,ty,vx,vy,context)
                    head=torch.nn.Linear(768,1);head.load_state_dict(torch.load(out/'best.pth',weights_only=True,map_location='cpu'))
                    scores,_=modules['training'].infer(head,vx,vy)
            else:
                with team_modules(source,['patches','training','model']) as modules:
                    selector=modules['patches'].select_patches
                    train=OnlineFusionData(manifest,policy=policy,select_patches=selector,**kwargs)
                    validation=OnlineFusionData(val_manifest,policy=clean,select_patches=selector,**kwargs)
                    training=modules['training'];training.seed_all()
                    model=modules['model'].initialize(c['resnet_weights'])
                    # Checkpoint cadence changes I/O only; retain loss/optimizer/batch/model protocol.
                    training.SAVE_EVERY=c['checkpoint_every_updates']
                    stop={'requested':False}
                    previous=signal.getsignal(signal.SIGUSR1)
                    signal.signal(signal.SIGUSR1,lambda *_:stop.update(requested=True))
                    original_save=training.atomic_checkpoint
                    def save(path,state):
                        original_save(path,state)
                        if Path(path).name=='last.pth' and stop['requested']:
                            raise InterruptedError('Scheduler stop requested; durable checkpoint saved, resume required')
                    training.atomic_checkpoint=save
                    try:
                        training.fit(model,train,validation,out,context,torch.device(c['device']),
                                     epochs=50 if c['mode']=='full' else c['pilot_epochs'])
                    finally:signal.signal(signal.SIGUSR1,previous)
                    saved=torch.load(out/'best.pth',map_location='cpu',weights_only=True)
                    model.load_state_dict(saved['model']);scores,_=training.score(model,validation,torch.device(c['device']))
                    vy=validation.labels
            with (out/'validation_predictions.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['relative_path','label','score_ai','prediction','threshold','comparison']);w.writeheader()
                for row,y,score in zip(manifest['validation'],vy,scores):
                    w.writerow(dict(relative_path=relative(row,Path(ref.config['data_root'])),label=int(y),score_ai=float(score),prediction=int(score>=.5),threshold=.5,comparison='>='))
            atomic(out/'run_complete.json',dict(status='passed',model=c['model'],mode=c['mode'],
                elapsed_seconds=time.monotonic()-started,checkpoint_sha256=sha(out/'best.pth'),validation_predictions_sha256=sha(out/'validation_predictions.csv'),
                training_feature_cache=c.get('training_feature_cache','none'),
                note='Training and clean validation only. No test metrics or performance improvement claimed.'))
        except BaseException as exc:
            atomic(out/'failure.json',dict(type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),time=time.time()))
            raise

if __name__=='__main__':main()
