"""Validation-only four-condition comparison of the probability Pilot heads.

By default compares the three completed arms: original (25/25/25/25), reduced
(Clean 50%, others 1/6 each) and clean-only (100% Clean). Use --arms to select a
subset and --output-name to keep new runs from overwriting an existing result.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .local_validation import Reference,read,sha,identity,environment,relative
from .e7d_train import validate_cache
from .e7d_pairs import atomic
from .e7d_robustness import CONDITIONS,make_inputs
from .team_runtime import load_encoder,team_modules


def check_rows(groups,reference,n_validation=200,n_per_class=100):
    if set(groups)!={'train','validation'}:raise ValueError('Pilot train/validation only')
    rows=groups['validation']
    if len(rows)!=n_validation or sum(r['label']==1 for r in rows)!=n_per_class:raise ValueError(f'Expected balanced {n_validation} validation rows')
    allowed={identity(r) for r in reference}
    if len({identity(r) for r in rows})!=n_validation or any(identity(r) not in allowed for r in rows):raise ValueError('Wrong validation population')
    return rows


def parity(pred,previous):
    old={(r['relative_path'],int(r['label'])):float(r['score_ai']) for r in previous if r['split']=='validation'}
    keys=[(r['relative_path'],r['label']) for r in pred]
    if len(old)!=len(keys) or set(keys)!=set(old):raise ValueError('Clean prediction identities differ')
    errors=[abs(r['score_ai']-old[k]) for r,k in zip(pred,keys)]
    return dict(n=len(errors),max_absolute_error=max(errors),mean_absolute_error=float(np.mean(errors)),
                threshold_disagreements=sum((r['score_ai']>=.5)!=(old[k]>=.5) for r,k in zip(pred,keys)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path.home()/'CV-Project')
    p.add_argument('--baseline',type=Path,default=Path('/project/mscaispod2026/rsunba/drive_download/full_20261104_220415'))
    p.add_argument('--image-root',type=Path,default=Path('/project/mscaispod2026/rsunba/GenImage_raw/GenImage'))
    p.add_argument('--arms',default='original,reduced,clean',help='Comma-separated arm names under the pilot dir')
    p.add_argument('--pilot-dir',default='probability_pilot_seed42',help='Subdirectory under e7d_runs holding the arms')
    p.add_argument('--output-name',default='validation_perturbations',help='Subdirectory under the pilot dir')
    p.add_argument('--validation-per-class',type=int,default=100,help='Balanced validation size per class (default 100 -> 200 total)')
    a=p.parse_args()
    arms=[arm.strip() for arm in a.arms.split(',') if arm.strip()]
    if not arms:raise SystemExit('At least one arm required')
    import torch
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA job required')
    device=torch.device('cuda');code=a.project/'e7d_gpu_handoff';source=code/'reference/E7_D'
    work=a.project/'e7d_runs'/a.pilot_dir;out=work/a.output_name
    if out.exists():raise FileExistsError('Output already exists; choose another --output-name')
    ref=Reference(a.baseline);records={};weights={};previous={};contexts={}
    for arm in arms:
        run=work/arm/'train';done=read(run/'completed.json');ctx=read(run/'run.json')
        if done['status']!='passed' or done['mode']!='pilot' or sha(run/'best.pth')!=done['checkpoint_sha256']:raise ValueError(f'{arm}: pilot checkpoint not verified')
        if sha(run/'predictions.csv')!=done['predictions_sha256']:raise ValueError(f'{arm}: predictions changed')
        cache=work/arm/'paired_cache'
        if sha(cache/'ready.json')!=ctx['cache_ready_sha256']:raise ValueError(f'{arm}: wrong training cache')
        rec=validate_cache(cache,source)
        if rec['context']['manifest_sha256']!=ref.binding['manifest_sha256'] or rec['context']['clip_sha256']!=ref.binding['clip_sha256']:raise ValueError(f'{arm}: reference mismatch')
        records[arm]=check_rows(rec['groups'],ref.dev['validation'],2*a.validation_per_class,a.validation_per_class)
        weights[arm]=torch.load(run/'best.pth',map_location='cpu',weights_only=True)
        if any(weights[arm]['context'][k]!=v for k,v in ctx.items()):raise ValueError(f'{arm}: checkpoint context mismatch')
        with (run/'predictions.csv').open() as f:previous[arm]=list(csv.DictReader(f))
        contexts[arm]=dict(checkpoint_sha256=done['checkpoint_sha256'],run_sha256=sha(run/'run.json'),cache_ready_sha256=ctx['cache_ready_sha256'],policy=rec['context']['policy'])
    rows=records[arms[0]]
    for arm in arms[1:]:
        if records[arm]!=rows:raise ValueError('Arms have different validation rows')
    out.mkdir()
    atomic(out/'run.json',dict(arms=contexts,rows_sha256=identity(rows),runtime=environment(),threshold=.5,comparison='>=',split='validation',batch_size=8,
         conditions={k:v.parameters() for k,v in CONDITIONS.items()},small_image_policy='clean_fallback',script_sha256=sha(__file__),
         support_sha256={n:sha(code/'integration'/n) for n in ('e7d_robustness.py','e7d_train.py','e7d_pairs.py','team_runtime.py','online_training.py','local_validation.py','clip_parity.py')},
         augmentation_sha256={n:sha(code/'augmentation'/n) for n in ('pipeline.py','image_augmentations.py')}))
    try:
        encoder=load_encoder(ref,a.project/'UniversalFakeDetect',a.project/'weights/clip/ViT-L-14.pt',device)
        summary={};checks={};export=[]
        with team_modules(source,['model','patches','metrics']) as modules:
            models={}
            for arm,w in weights.items():
                model=modules['model'].Fusion('E7-D');model.load_state_dict(w['model'],strict=True)
                models[arm]=model.eval().requires_grad_(False).to(device)
            for condition,c in CONDITIONS.items():
                preds={arm:[] for arm in models}
                for start in range(0,len(rows),8):
                    batch=rows[start:start+8];inputs=[];patches=[];audits=[]
                    for row in batch:
                        rel=relative(row,Path(ref.config['data_root']))
                        tensor,patch,audit=make_inputs((a.image_root/rel).read_bytes(),row,c,modules['patches'].select_patches)
                        inputs.append(tensor);patches.append(patch);audits.append(dict(relative_path=rel,image_id=rel,split='validation',label=row['label'],source_sha256=row['sha256'],condition=condition,parameters=c.parameters(),**audit))
                    with torch.inference_mode(),torch.autocast('cuda',enabled=False):
                        features=encoder.encode_image(torch.stack(inputs).to(device).float()).float()
                    patches=torch.from_numpy(np.stack(patches)).to(device)
                    if not torch.isfinite(features).all():raise ValueError('Nonfinite CLIP features')
                    for arm,model in models.items():
                        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(patches,features)
                        scores=logits.float().double().sigmoid().cpu().numpy()
                        if not np.isfinite(scores).all():raise ValueError('Nonfinite scores')
                        for audit,score in zip(audits,scores):preds[arm].append(dict(audit,arm=arm,score_ai=float(score),prediction=int(score>=.5),status='ok'))
                    print(condition,min(start+8,len(rows)),len(rows),flush=True)
                summary[condition]={}
                for arm,pred in preds.items():
                    export.extend(pred);y=np.array([r['label'] for r in pred]);scores=np.array([r['score_ai'] for r in pred])
                    summary[condition][arm]=dict(modules['metrics'].metrics(y,scores,.5),fallbacks=sum(bool(r['fallback_reason']) for r in pred))
                    if condition=='clean':checks[arm]=parity(pred,previous[arm])
        with (out/'predictions.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(export[0]));writer.writeheader()
            writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in export)
        atomic(out/'summary.json',dict(metrics=summary,clean_parity=checks,n_validation=2*a.validation_per_class,failures=0,exploratory=True,arms=arms))
        atomic(out/'completed.json',dict(status='passed',summary_sha256=sha(out/'summary.json'),predictions_sha256=sha(out/'predictions.csv')))
    except BaseException as exc:
        atomic(out/'failure.json',dict(error=str(exc),type=type(exc).__name__));raise

if __name__=='__main__':main()
