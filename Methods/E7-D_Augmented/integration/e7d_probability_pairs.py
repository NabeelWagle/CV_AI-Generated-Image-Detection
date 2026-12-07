"""E7-D paired cache preparation using the locked E0 augmentation protocol.

No augmented images are saved. CLIP features AND DCT patches are cached on disk.
Reference E7-D source is imported read-only and its default CLIP transform unused.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

from .local_validation import Reference, read, sha, identity, environment, relative
from .clip_parity import selection_records, verified_rgb
from .online_training import TrainingPolicy, e0_tensor
from .team_runtime import team_modules, load_encoder


def atomic(path,value):
    p=Path(path);t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');t.replace(p)


@contextmanager
def exclusive_lock(folder):
    with (Path(folder)/'.writer.lock').open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def paired_input(raw,row,split,data_root,policy,selector):
    rel=relative(row,Path(data_root))
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with verified_rgb(raw,row) as rgb:
            assigned=policy.select(rel) if split=='train' else None
            from augmentation.pipeline import Corruption
            c=assigned or Corruption()
            actual=c;reason=''
            if c.name=='resolution' and (rgb.width<c.size[0] or rgb.height<c.size[1]) and policy.small_image_policy=='clean_fallback':
                actual=Corruption();reason='original dimension smaller than resolution target'
            audit=dict(relative_path=rel,split=split,label=row['label'],source_sha256=row['sha256'],
                       assigned_condition=c.name,executed_condition=actual.name,parameters=c.parameters(),
                       fallback_reason=reason,width=rgb.width,height=rgb.height)
            with actual.apply(rgb) as processed:
                pixels=np.asarray(processed,np.uint8).copy()
                audit['augmented_pixel_sha256']=hashlib.sha256(str(processed.size).encode()+pixels.tobytes()).hexdigest()
                tensor=e0_tensor(processed)
                patches,coords=selector(pixels)
                if patches.shape!=(4,3,32,32) or patches.dtype!=np.uint8 or coords.shape!=(4,2):
                    raise ValueError('Invalid DCT patch output')
                audit['coordinates']=coords.tolist()
                return tensor,patches.copy(),audit


def validate_groups(groups):
    development={};test={}
    for split,rows in groups.items():
        if not rows or {r['label'] for r in rows}!={0,1}:raise ValueError('Both classes required: '+split)
        local=set()
        for r in rows:
            key=r['pixel_sha256']
            if key in local:raise ValueError('Duplicate content within split')
            local.add(key)
            target=test if split.startswith('test_') else development
            if not split.startswith('test_') and key in target:raise ValueError('Development split overlap')
            if key in target and target[key]!=r['label']:raise ValueError('Content label conflict')
            target[key]=r['label']
    if set(test)&set(development):raise ValueError('Test/development overlap')


def build_split(folder,rows,split,image_root,data_root,policy,selector,encoder,device,chunk_size=32,resume=False):
    """Chunk commits enable resume; no uncommitted bytes are trusted."""
    import torch
    if type(chunk_size) is not int or chunk_size<1:raise ValueError('Positive chunk size required')
    folder=Path(folder);folder.mkdir(exist_ok=True)
    index_path=folder/'index.json';n=len(rows)
    binding=identity(dict(rows=rows,split=split,policy=policy.metadata(),chunk_size=chunk_size))
    if index_path.exists():
        if not resume:raise FileExistsError(index_path)
        index=read(index_path)
        if index['binding']!=binding:raise ValueError('Split identity changed')
    else:
        if any(folder.iterdir()):raise ValueError('Partial initialization: use a fresh cache')
        from numpy.lib.format import open_memmap
        for name,dtype,shape in [('clip.npy',np.float32,(n,768)),('patches.npy',np.uint8,(n,4,3,32,32))]:
            arr=open_memmap(folder/name,mode='w+',dtype=dtype,shape=shape);arr.flush();del arr
        index=dict(binding=binding,n=n,chunks=[]);atomic(index_path,index)
    clip=np.load(folder/'clip.npy',mmap_mode='r+',allow_pickle=False)
    patches=np.load(folder/'patches.npy',mmap_mode='r+',allow_pickle=False)
    if clip.shape!=(n,768) or clip.dtype!=np.float32 or patches.shape!=(n,4,3,32,32) or patches.dtype!=np.uint8:
        raise ValueError('Cache format mismatch')
    cursor=0
    for block in index['chunks']:
        a,b=block['start'],block['end']
        if a!=cursor or b!=min(a+chunk_size,n):raise ValueError('Invalid committed sequence')
        audits=folder/block['audit']
        if audits.name!=block['audit'] or sha(audits)!=block['audit_sha256']:raise ValueError('Audit modified')
        if hashlib.sha256(clip[a:b].tobytes()+patches[a:b].tobytes()).hexdigest()!=block['data_sha256']:
            raise ValueError('Committed paired cache modified')
        cursor=b
    encoder.eval()
    for start in range(cursor,n,chunk_size):
        end=min(start+chunk_size,n);tensors=[];audits=[]
        try:
            for i in range(start,end):
                row=rows[i];rel=relative(row,Path(data_root));path=Path(image_root)/rel
                # Shared roots may symlink to another mount. Authenticated bytes are authoritative.
                tensor,patch,audit=paired_input(path.read_bytes(),row,split,data_root,policy,selector)
                tensors.append(tensor);patches[i]=patch;audits.append(audit)
            x=torch.stack(tensors).to(device)
            with torch.no_grad(),torch.autocast(device_type=x.device.type,enabled=False):
                result=encoder.encode_image(x.float()).float().cpu().numpy()
            if result.shape!=(end-start,768) or not np.isfinite(result).all():raise ValueError('Invalid CLIP features')
            clip[start:end]=result;clip.flush();patches.flush()
            name=f'audit_{start:09d}_{end:09d}.json';atomic(folder/name,audits)
            index['chunks'].append(dict(start=start,end=end,audit=name,audit_sha256=sha(folder/name),
                data_sha256=hashlib.sha256(clip[start:end].tobytes()+patches[start:end].tobytes()).hexdigest()))
            atomic(index_path,index)
            print(f'{split}: {end}/{n}',flush=True)
        except Exception as exc:
            atomic(folder/'failure.json',dict(start=start,end=end,type=type(exc).__name__,error=str(exc)))
            raise
    return dict(n=n,index_sha256=sha(index_path),files={name:sha(folder/name) for name in ('clip.npy','patches.npy')})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','e0-run','image-root','e7d-root','ufd-root','clip-weights','parity-summary','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--policy-config',type=Path,help='Exploratory pilot-only policy; original E0 run remains unchanged')
    p.add_argument('--selection',type=Path);p.add_argument('--per-class',type=int)
    p.add_argument('--device',choices=('cpu','mps','cuda'),default='cpu')
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.batch_size<1 or (a.per_class is not None and (a.per_class<1 or not a.selection)):
        p.error('Positive batch-size; per-class requires selection and must be positive')
    ref=Reference(a.baseline);e0=read(a.e0_run);gate=read(a.parity_summary)
    if e0['manifest_sha256']!=ref.binding['manifest_sha256'] or e0['clip_sha256']!=ref.binding['clip_sha256']:
        raise ValueError('E0 run identity differs from original reference')
    if gate['status']!='passed' or gate.get('n',0)<2 or gate['clip_sha256']!=ref.binding['clip_sha256'] or gate['manifest_sha256']!=ref.binding['manifest_sha256']:
        raise ValueError('Matching real CLIP parity required')
    if sha(a.clip_weights)!=ref.binding['clip_sha256']:raise ValueError('Wrong CLIP weights')
    policy_config=read(a.policy_config) if a.policy_config else e0['config']
    if a.policy_config and not a.selection:raise ValueError('Policy override is limited to a selected Pilot')
    if policy_config.get('seed',42)!=42:raise ValueError('Pilot seed must remain 42')
    policy=TrainingPolicy(policy_config['choices'],42,policy_config['small_image_policy'])
    groups={s:ref.dev[s] for s in ('train','validation','calibration')}
    groups.update({'test_'+s:rows for s,rows in ref.tests.items()})
    if a.selection:
        records=selection_records(ref,a.selection)
        groups={s:[ref.rows(s)[r['cache_row']] for r in records if r['split']==s] for s in ('train','validation')}
        # Selected subsets must also be disjoint from ALL calibration and test rows.
        forbidden={r['pixel_sha256'] for r in ref.dev['calibration']}
        forbidden.update(r['pixel_sha256'] for rows in ref.tests.values() for r in rows)
        if any(r['pixel_sha256'] in forbidden for rows in groups.values() for r in rows):raise ValueError('Selection leakage')
        if a.per_class:
            groups={
                s:[r for label in (0,1) for r in [x for x in rows if x['label']==label][:a.per_class]] for s,rows in groups.items()}
            if any(len(rows)!=2*a.per_class for rows in groups.values()):raise ValueError('Insufficient selected samples')
    validate_groups(groups)
    out=a.output.resolve();protected=[a.baseline,a.image_root,a.e7d_root,a.ufd_root,a.clip_weights,a.e0_run,a.parity_summary]
    if a.selection:protected.append(a.selection)
    if a.policy_config:protected.append(a.policy_config)
    if any(out.is_relative_to(src.resolve()) or src.resolve().is_relative_to(out) for src in protected):raise ValueError('Cache overlaps input')
    sources={f.name:sha(f) for f in sorted(a.e7d_root.glob('*.py'))}
    context=dict(protocol='e7d-e0-paired-v1',groups_sha256=identity(groups),policy=policy.metadata(),
        mode='pilot' if a.selection else 'full',selection_sha256=sha(a.selection) if a.selection else None,per_class=a.per_class,
        manifest_sha256=ref.binding['manifest_sha256'],test_manifest_sha256=sha(ref.root/'test_manifest.json'),
        e0_run_sha256=sha(a.e0_run),clip_sha256=sha(a.clip_weights),e7d_source=sources,
        ufd_source={n:sha(a.ufd_root/n) for n in ref.binding['ufd_files']},runtime=environment(),device=a.device,batch_size=a.batch_size,
        parity_sha256=sha(a.parity_summary),script_sha256=sha(__file__),
        online_training_sha256=sha(Path(__file__).with_name('online_training.py')),
        preprocessing='E0 RGB whole-image bicubic224 numpy FP32 CLIP normalization; no default CLIP transform',
        images_saved=False,features_saved=True,patches_saved=True)
    if a.policy_config:context.update(policy_config_sha256=sha(a.policy_config),exploratory_followup=True)
    context=json.loads(json.dumps(context));out.mkdir(parents=True,exist_ok=a.resume)
    with exclusive_lock(out):
        marker=out/'context.json'
        if marker.exists():
            if not a.resume or read(marker)!=context:raise ValueError('Resume configuration changed')
        else:
            if a.resume:raise ValueError('No context to resume')
            atomic(marker,context)
        encoder=load_encoder(ref,a.ufd_root,a.clip_weights,a.device)
        files={};splits={}
        with team_modules(a.e7d_root,['patches']) as modules:
            for split,rows in groups.items():
                result=build_split(out/split,rows,split,a.image_root,ref.config['data_root'],policy,
                                   modules['patches'].select_patches,encoder,a.device,a.batch_size,a.resume)
                splits[split]=result
                for name,digest in result['files'].items():files[split+'/'+name]=digest
        atomic(out/'ready.json',dict(context=context,groups=groups,files=files,splits=splits))
        print('READY',out,flush=True)

if __name__=='__main__':main()
