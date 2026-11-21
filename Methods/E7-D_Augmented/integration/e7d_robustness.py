"""Streaming paired E7-D/E0+Aug robustness inference; no training or feature caches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import warnings
import uuid

import numpy as np
from PIL import Image

from augmentation.pipeline import Corruption
from .clip_parity import verified_rgb
from .local_validation import Reference,read,sha,identity,environment,relative
from .online_training import e0_tensor
from .e7d_pairs import atomic,exclusive_lock
from .team_runtime import load_encoder,team_modules

CONDITIONS={'clean':Corruption(),'jpeg':Corruption('jpeg',quality=65,subsampling=2),
            'resolution':Corruption('resolution',size=112,downsampling='bicubic',upsampling='bicubic',restore_size=True),
            'blur':Corruption('blur',sigma=3)}


def make_inputs(raw,row,corruption,selector):
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with verified_rgb(raw,row) as rgb:
            executed=corruption;reason=''
            if corruption.name=='resolution' and (rgb.width<112 or rgb.height<112):
                executed=Corruption();reason='original dimension smaller than resolution target'
            audit=dict(assigned_condition=corruption.name,executed_condition=executed.name,
                fallback_reason=reason,width=rgb.width,height=rgb.height)
            with executed.apply(rgb) as im:
                pixels=np.asarray(im,np.uint8).copy();tensor=e0_tensor(im)
                patches,coords=selector(pixels)
                if patches.shape!=(4,3,32,32) or patches.dtype!=np.uint8:raise ValueError('Invalid DCT patches')
                audit.update(augmented_pixel_sha256=hashlib.sha256(str(im.size).encode()+pixels.tobytes()).hexdigest(),coordinates=coords.tolist())
                return tensor,patches.copy(),audit


def evaluate_chunk(records,source,condition,root,data_root,selector,encoder,e7d,e0,device,batch_size):
    import torch
    result=[];pending=[]
    def flush():
        if not pending:return
        tensors=torch.stack([p[1] for p in pending]).to(device)
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=False):
            features=encoder.encode_image(tensors.float()).float()
            s0=e0(features.cpu()).sigmoid().flatten().numpy()
        patches=torch.from_numpy(np.stack([p[2] for p in pending])).to(device)
        with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits=e7d(patches,features)
        # Match reference training.score: convert BF16/FP32 logits to double before sigmoid.
        s7=logits.float().double().sigmoid().cpu().numpy()
        if not np.isfinite(features.cpu().numpy()).all() or not np.isfinite(s7).all() or not np.isfinite(s0).all():raise ValueError('Nonfinite inference')
        for (entry,_,_),a,b in zip(pending,s7,s0):entry.update(score_e7d=float(a),score_e0_aug=float(b))
        pending.clear()
    for row in records:
        rel=relative(row,data_root)
        entry=dict(source=source,relative_path=rel,image_id=source+'/val/'+rel.split('/val/',1)[-1],
            label=row['label'],sha256=row['sha256'],condition=condition,
            parameters=CONDITIONS[condition].parameters(),status='ok',error='',score_e7d=None,score_e0_aug=None)
        result.append(entry)
        try:
            raw=(root/rel).read_bytes()
            tensor,patches,audit=make_inputs(raw,row,CONDITIONS[condition],selector)
            entry.update(audit);pending.append((entry,tensor,patches))
        except (OSError,ValueError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
            entry.update(status='failed',error=str(exc))
        if len(pending)==batch_size:flush()
    flush();return result


def save_chunk(path,value):
    atomic(path,value);atomic(path.with_name(path.name+'.sha256.json'),{'sha256':sha(path)})


def load_chunk(path,signature,records):
    if sha(path)!=read(path.with_name(path.name+'.sha256.json'))['sha256']:raise ValueError('Committed score chunk changed')
    value=read(path)
    if value['signature']!=signature or value['rows_sha256']!=identity(records):raise ValueError('Score identity mismatch')
    if len(value['predictions'])!=len(records):raise ValueError('Missing scores')
    return value['predictions']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('baseline','train-run','e0-run','image-root','e7d-root','ufd-root','clip-weights','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--chunk-size',type=int,default=256);p.add_argument('--smoke-per-class',type=int)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.batch_size<1 or a.chunk_size<1 or (a.smoke_per_class is not None and a.smoke_per_class<1):p.error('Positive bounds required')
    import torch
    device=torch.device(a.device);torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ref=Reference(a.baseline);run=read(a.train_run/'run.json');done=read(a.train_run/'completed.json');checkpoint=a.train_run/'best.pth'
    if done['status']!='passed' or done['mode']!='full' or sha(checkpoint)!=done['checkpoint_sha256']:raise ValueError('Verified complete full E7-D run required')
    e0run=read(a.e0_run/'run.json');e0complete=read(a.e0_run/'run_complete.json');e0path=a.e0_run/'best.pth'
    if sha(e0path)!=e0complete['checkpoint_sha256'] or e0complete['status']!='passed':raise ValueError('Wrong E0+Aug checkpoint')
    if e0run['manifest_sha256']!=ref.binding['manifest_sha256'] or e0run['clip_sha256']!=ref.binding['clip_sha256']:raise ValueError('E0 data/encoder mismatch')
    for name,digest in run['e7d_code'].items():
        if sha(a.e7d_root/name)!=digest:raise ValueError('E7-D code changed')
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    ctx=weights['context']
    if any(ctx[k]!=v for k,v in run.items()) or ctx['model']!='E7-D':raise ValueError('E7-D checkpoint context mismatch')
    # Training's original cache context proves the full model used the same audited E0 rows/CLIP.
    # The path is supplied explicitly through train-run's sibling paired_cache.
    pairroot=a.train_run.parent/'paired_cache'
    pairctx=read(pairroot/'context.json')
    if sha(pairroot/'ready.json')!=run['cache_ready_sha256'] or read(pairroot/'ready.json')['context']!=pairctx:
        raise ValueError('Training cache identity changed')
    if pairctx['manifest_sha256']!=ref.binding['manifest_sha256'] or pairctx['test_manifest_sha256']!=sha(ref.root/'test_manifest.json') or pairctx['clip_sha256']!=ref.binding['clip_sha256']:
        raise ValueError('E7-D test population/encoder differs')
    out=a.output.resolve()
    for src in (a.baseline,a.train_run,a.e0_run,a.image_root,a.e7d_root,a.ufd_root,a.clip_weights):
        if out.is_relative_to(src.resolve()) or src.resolve().is_relative_to(out):raise ValueError('Output overlaps input')
    groups=ref.tests
    if a.smoke_per_class:
        groups={s:[r for y in (0,1) for r in [v for v in rows if v['label']==y][:a.smoke_per_class]] for s,rows in groups.items()}
    actual_runtime=environment();stable_runtime={k:v for k,v in actual_runtime.items() if k!='platform'}
    context=dict(protocol='e7d-e0aug-robustness-v1',e7d_checkpoint_sha256=sha(checkpoint),e0_checkpoint_sha256=sha(e0path),
        manifest_sha256=ref.binding['manifest_sha256'],test_manifest_sha256=sha(ref.root/'test_manifest.json'),
        clip_sha256=sha(a.clip_weights),groups_sha256=identity(groups),e7d_code=run['e7d_code'],
        runtime=stable_runtime,device=a.device,batch_size=a.batch_size,chunk_size=a.chunk_size,smoke_per_class=a.smoke_per_class,
        conditions={n:c.parameters() for n,c in CONDITIONS.items()},small_image_policy='clean_fallback',threshold=.5,comparison='>=',
        augmentation_sha256={n:sha(Path(__file__).resolve().parent.parent/'augmentation'/n) for n in ('pipeline.py','image_augmentations.py')},
        script_sha256=sha(__file__),support_sha256={n:sha(Path(__file__).with_name(n)) for n in ('online_training.py','clip_parity.py','local_validation.py','team_runtime.py','e7d_pairs.py')},
        ufd_source={n:sha(a.ufd_root/n) for n in ref.binding['ufd_files']},features_saved=False,augmented_images_saved=False)
    context=json.loads(json.dumps(context));signature=identity(context)
    if a.resume:
        if read(out/'run.json')!=context:raise ValueError('Evaluation identity changed')
    else:out.mkdir(parents=True,exist_ok=False);atomic(out/'run.json',context)
    atomic(out/('runtime_'+uuid.uuid4().hex+'.json'),actual_runtime)
    with exclusive_lock(out),team_modules(a.e7d_root,['model','patches','metrics']) as modules:
        try:
            encoder=load_encoder(ref,a.ufd_root,a.clip_weights,device)
            model=modules['model'].Fusion('E7-D');model.load_state_dict(weights['model'],strict=True);model=model.eval().requires_grad_(False).to(device)
            head=torch.nn.Linear(768,1);head.load_state_dict(torch.load(e0path,map_location='cpu',weights_only=True));head=head.eval().requires_grad_(False)
            tables=[];all_errors=0;fallbacks=0
            for source,rows in groups.items():
                by_condition={}
                for condition in CONDITIONS:
                    folder=out/source/condition;folder.mkdir(parents=True,exist_ok=True);predictions=[]
                    for start in range(0,len(rows),a.chunk_size):
                        records=rows[start:start+a.chunk_size];path=folder/f'{start:09d}.json'
                        if path.exists() and path.with_name(path.name+'.sha256.json').exists():
                            pred=load_chunk(path,signature,records)
                        else:
                            pred=evaluate_chunk(records,source,condition,a.image_root,Path(ref.config['data_root']),modules['patches'].select_patches,encoder,model,head,device,a.batch_size)
                            save_chunk(path,dict(signature=signature,rows_sha256=identity(records),predictions=pred))
                        predictions.extend(pred);print(source,condition,min(start+a.chunk_size,len(rows)),len(rows),flush=True)
                    with (folder/'predictions.csv').open('w',newline='') as f:
                        fields=sorted({k for r in predictions for k in r})
                        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                        writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in predictions)
                    by_condition[condition]=predictions
                    all_errors+=sum(r['status']!='ok' for r in predictions);fallbacks+=sum(bool(r.get('fallback_reason')) for r in predictions)
                clean={r['image_id']:r for r in by_condition['clean'] if r['status']=='ok'}
                for condition,pred in by_condition.items():
                    valid=[r for r in pred if r['status']=='ok' and r['image_id'] in clean]
                    if {r['label'] for r in valid}!={0,1}:raise ValueError('Both classes required for matched metrics')
                    for name,key in [('e7d_aug','score_e7d'),('e0_aug','score_e0_aug')]:
                        y=np.array([r['label'] for r in valid]);scores=np.array([r[key] for r in valid]);base=np.array([clean[r['image_id']][key] for r in valid])
                        current=modules['metrics'].metrics(y,scores,.5);original=modules['metrics'].metrics(y,base,.5)
                        tables.append(dict(source=source,condition=condition,model=name,n_attempted=len(rows),n_valid=len(valid),n_errors=sum(r['status']!='ok' for r in pred),n_fallbacks=sum(bool(r.get('fallback_reason')) for r in pred),
                            accuracy=current['accuracy'],auroc=current['auroc'],ap=current['ap'],paired_clean_accuracy=original['accuracy'],accuracy_drop=original['accuracy']-current['accuracy']))
            with (out/'metrics_by_source.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
            summary={}
            for condition in CONDITIONS:
                summary[condition]={}
                for modelname in ('e7d_aug','e0_aug'):
                    selected=[r for r in tables if r['condition']==condition and r['model']==modelname]
                    summary[condition][modelname]={k:float(np.mean([r[k] for r in selected])) for k in ('accuracy','auroc','ap','accuracy_drop')}
            atomic(out/'summary.json',dict(macro8=summary,failures=all_errors,resolution_fallbacks=fallbacks,threshold=.5,smoke_per_class=a.smoke_per_class))
            atomic(out/'completed.json',dict(status='passed',signature=signature,summary_sha256=sha(out/'summary.json'),metrics_sha256=sha(out/'metrics_by_source.csv')))
        except BaseException as exc:atomic(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)));raise

if __name__=='__main__':main()
