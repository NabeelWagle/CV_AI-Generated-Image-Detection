"""Train the NEW E7-D using identity-bound paired caches; reference code unchanged."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from .local_validation import read,sha,identity,environment
from .e7d_pairs import atomic,exclusive_lock,validate_groups
from .team_runtime import team_modules


def validate_cache(cache,e7d_root):
    cache=Path(cache);rec=read(cache/'ready.json')
    if rec['context']!=read(cache/'context.json') or rec['context']['protocol']!='e7d-e0-paired-v1':
        raise ValueError('Paired cache context mismatch')
    if identity(rec['groups'])!=rec['context']['groups_sha256']:raise ValueError('Rows changed')
    validate_groups(rec['groups'])
    for name,digest in rec['context']['e7d_source'].items():
        if sha(Path(e7d_root)/name)!=digest:raise ValueError('Reference code changed: '+name)
    for name,digest in rec['files'].items():
        path=cache/name
        if not path.resolve().is_relative_to(cache.resolve()) or sha(path)!=digest:raise ValueError('Paired cache changed: '+name)
    rec['relative_paths']={}
    for split,meta in rec['splits'].items():
        rec['relative_paths'][split]=[]
        index_path=cache/split/'index.json'
        if sha(index_path)!=meta['index_sha256']:raise ValueError('Cache index changed')
        index=read(index_path)
        for block in index['chunks']:
            audit=cache/split/block['audit']
            if not audit.resolve().is_relative_to((cache/split).resolve()) or sha(audit)!=block['audit_sha256']:
                raise ValueError('Paired audit changed')
            entries=read(audit)
            source_rows=rec['groups'][split][block['start']:block['end']]
            if len(entries)!=len(source_rows):raise ValueError('Audit row count mismatch')
            for entry,row in zip(entries,source_rows):
                if entry['source_sha256']!=row['sha256'] or entry['label']!=row['label'] or entry['split']!=split:
                    raise ValueError('Audit row identity mismatch')
                rec['relative_paths'][split].append(entry['relative_path'])
        if len(rec['relative_paths'][split])!=len(rec['groups'][split]):raise ValueError('Incomplete paired audit')
    for split,rows in rec['groups'].items():
        for name,dtype,shape in [('clip.npy',np.float32,(len(rows),768)),('patches.npy',np.uint8,(len(rows),4,3,32,32))]:
            array=np.load(cache/split/name,mmap_mode='r',allow_pickle=False)
            if array.dtype!=dtype or array.shape!=shape:raise ValueError('Paired cache format mismatch')
            if name=='clip.npy' and not np.isfinite(array).all():raise ValueError('Nonfinite feature cache')
    return rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('cache','e7d-root','resnet-weights','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--pilot-epochs',type=int,default=1)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    import torch
    torch.set_num_threads(4)
    rec=validate_cache(a.cache,a.e7d_root);pilot=rec['context']['mode']=='pilot'
    if pilot and not 1<=a.pilot_epochs<=30:raise ValueError('Pilot limited to 1..30 epochs')
    if not pilot and (a.device!='cuda' or len(rec['groups']['train'])!=291508 or len(rec['groups']['validation'])!=16193):
        raise ValueError('Formal experiment requires full splits and CUDA')
    if not pilot and ('calibration' not in rec['groups'] or sum(s.startswith('test_') for s in rec['groups'])!=8):
        raise ValueError('Formal evaluation requires calibration and eight sources')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA allocation required')
    out=a.output.resolve()
    if any(out.is_relative_to(x.resolve()) or x.resolve().is_relative_to(out) for x in (a.cache,a.e7d_root,a.resnet_weights)):
        raise ValueError('Output overlaps input')
    context=dict(cache_ready_sha256=sha(a.cache/'ready.json'),model='E7-D',
                 resnet_sha256=sha(a.resnet_weights),runtime=environment(),device=a.device,
                 epochs=a.pilot_epochs if pilot else 50,runner_sha256=sha(__file__),
                 e7d_code=rec['context']['e7d_source'],primary_threshold=.5,comparison='>=')
    if a.resume:
        if read(out/'run.json')!=context:raise ValueError('Run identity differs')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic(out/'run.json',context)
    start=time.monotonic()
    with exclusive_lock(out),team_modules(a.e7d_root,['training','model','metrics']) as modules:
        try:
            trainer=modules['training'];trainer.seed_all()
            def data(split):
                rows=rec['groups'][split]
                return trainer.SplitData(np.load(a.cache/split/'patches.npy',mmap_mode='r',allow_pickle=False),
                    np.asarray([r['label'] for r in rows],np.float32),np.load(a.cache/split/'clip.npy',mmap_mode='r',allow_pickle=False))
            model=modules['model'].initialize(a.resnet_weights,'E7-D')
            trainer.fit(model,data('train'),data('validation'),out,context,torch.device(a.device),epochs=context['epochs'])
            checkpoint=torch.load(out/'best.pth',map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['model'])
            validation=data('validation');scores,loss=trainer.score(model,validation,torch.device(a.device))
            summary=dict(validation_loss=loss,validation=modules['metrics'].metrics(validation.labels,scores,.5))
            splits=['validation'];threshold=.5
            if not pilot:
                calibration=data('calibration');cal_scores,_=trainer.score(model,calibration,torch.device(a.device))
                threshold=modules['metrics'].select_threshold(calibration.labels,cal_scores)
                atomic(out/'threshold.json',dict(threshold=float(threshold),comparison='>=',source='independent calibration',checkpoint_sha256=sha(out/'best.pth')))
                splits += [s for s in rec['groups'] if s.startswith('test_')]
            metrics=[]
            with (out/'predictions.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['split','relative_path','label','score_ai','default_prediction','calibrated_prediction']);writer.writeheader()
                for split in splits:
                    dataset=data(split)
                    pred,_=trainer.score(model,dataset,torch.device(a.device))
                    for i,(row,score) in enumerate(zip(rec['groups'][split],pred)):
                        writer.writerow(dict(split=split,relative_path=rec['relative_paths'][split][i],label=row['label'],score_ai=float(score),
                            default_prediction=int(score>=.5),calibrated_prediction='' if pilot else int(score>=threshold)))
                    for name,t in [('default',.5)]+([] if pilot else [('calibrated',threshold)]):
                        metrics.append(dict(split=split,threshold_type=name,threshold=float(t),**modules['metrics'].metrics(dataset.labels,pred,t)))
            atomic(out/'metrics.json',dict(summary=summary,by_split=metrics))
            atomic(out/'completed.json',dict(status='passed',mode='pilot' if pilot else 'full',checkpoint_sha256=sha(out/'best.pth'),
                predictions_sha256=sha(out/'predictions.csv'),elapsed_seconds_this_invocation=time.monotonic()-start))
        except BaseException as exc:
            atomic(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)));raise

if __name__=='__main__':main()
