"""Explicit, bounded real-CLIP parity gate; never downloads weights or trains."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image

from .local_validation import Reference, sha, read, write, table, environment, relative
from .online_training import e0_tensor


def compare_features(actual, reference, *, atol=1e-4, rtol=1e-4, cosine_min=.99999):
    a=np.asarray(actual,dtype=np.float64);b=np.asarray(reference,dtype=np.float64)
    if a.shape != (768,) or b.shape != (768,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected finite 768-dimensional features')
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    if denom == 0: raise ValueError('Zero-norm feature')
    cosine=float(np.clip(np.dot(a,b)/denom,-1,1));diff=np.abs(a-b)
    return dict(max_abs_error=float(diff.max()),mean_abs_error=float(diff.mean()),
        cosine_similarity=cosine,coordinate_tolerance_passed=bool(np.allclose(a,b,atol=atol,rtol=rtol)),
        passed=bool(np.allclose(a,b,atol=atol,rtol=rtol) and cosine>=cosine_min))


def selection_records(ref,path):
    selected=read(path)
    if selected['manifest_sha256']!=sha(ref.root/'manifest.json') or selected['test_manifest_sha256']!=sha(ref.root/'test_manifest.json'):
        raise ValueError('Selection is bound to different manifests')
    seen=set();records=[]
    for r in selected['rows']:
        split=r['cache_split']
        if split not in ('train','validation') or r['split']!=split: raise ValueError('Unexpected split')
        if type(r['cache_row']) is not int or not 0 <= r['cache_row'] < len(ref.rows(split)):
            raise ValueError('Invalid selection cache row')
        original=ref.rows(split)[r['cache_row']]
        if (r['original_path']!=original['path'] or r['sha256']!=original['sha256']
            or r['pixel_sha256']!=original['pixel_sha256'] or r['label']!=original['label']
            or r['relative_path']!=relative(original,Path(ref.config['data_root']))):
            raise ValueError('Selected identity differs from source row')
        if r['pixel_sha256'] in seen: raise ValueError('Duplicate selected content')
        seen.add(r['pixel_sha256']);records.append(r)
    return records


def verified_rgb(raw,record):
    if hashlib.sha256(raw).hexdigest()!=record['sha256']:raise ValueError('Image hash mismatch')
    with Image.open(io.BytesIO(raw)) as im:
        if getattr(im,'n_frames',1)!=1:raise ValueError('Multiframe image')
        rgb=im.convert('RGB')
    digest=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
    if digest!=record['pixel_sha256']:
        rgb.close();raise ValueError('Image pixel identity mismatch')
    return rgb


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','ufd-root','clip-weights','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--selection',type=Path);p.add_argument('--image-root',type=Path)
    p.add_argument('--limit',type=int,default=16);p.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    a=p.parse_args()
    if not 1<=a.limit<=1000:p.error('limit must be 1..1000; start with 2 or 16')
    if bool(a.selection)!=bool(a.image_root):p.error('selection and image-root must be supplied together')
    ref=Reference(a.baseline);out=a.output.resolve()
    for protected in [ref.root,a.ufd_root.resolve(),a.clip_weights.resolve(),*( [a.image_root.resolve()] if a.image_root else [])]:
        if out.is_relative_to(protected) or protected.is_relative_to(out):raise ValueError('Output overlaps an input')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'environment.json',environment())
    try:
        if not a.clip_weights.is_file() or not a.ufd_root.is_dir():raise FileNotFoundError('Explicit local UFD source and CLIP weights required; no download attempted')
        if sha(a.clip_weights)!=ref.binding['clip_sha256']:raise ValueError('Wrong CLIP weights')
        for name,digest in ref.binding['ufd_files'].items():
            path=a.ufd_root/name
            if not path.is_file() or sha(path)!=digest:raise ValueError('UFD source differs from E0: '+name)
        import torch
        if 'models' in sys.modules:raise RuntimeError('Use a fresh process for UFD imports')
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(a.ufd_root.resolve()))
        from models.clip import clip
        torch.manual_seed(42);torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model,_=clip.load(str(a.clip_weights.resolve()),device='cpu',jit=False)
        visual=model.visual
        if visual.input_resolution!=224 or visual.output_dim!=768 or len(visual.transformer.resblocks)!=24 or tuple(visual.conv1.kernel_size)!=(14,14):
            raise ValueError('Not the expected ViT-L/14')
        model=model.float().requires_grad_(False).eval().to(a.device)
        threshold=read(ref.root/'threshold.json')
        if sha(ref.root/'best.pth')!=threshold['checkpoint_sha256']:raise ValueError('Head hash mismatch')
        head=torch.nn.Linear(768,1);head.load_state_dict(torch.load(ref.root/'best.pth',map_location='cpu',weights_only=True));head.eval()
        records=[]
        if a.selection:
            records=selection_records(ref,a.selection)
        else:
            for generator,group in ref.examples.items():
                lookup={r['path']:i for i,r in enumerate(ref.tests[generator])}
                for r in group:
                    records.append(dict(r,relative_path=relative(r,Path(ref.config['data_root'])),
                                        cache_split='test_'+generator,cache_row=lookup[r['path']],split='test'))
        # Interleave classes, including both when limit>=2; identity remains manifest-bound.
        groups=[[r for r in records if r['label']==label] for label in (0,1)]
        records=[r for pair in zip(*groups) for r in pair][:a.limit]
        if not records:raise ValueError('No samples')
        results=[]
        archive=tarfile.open(ref.root/'fixed_examples_48.tar.gz') if not a.selection else None
        try:
            for r in records:
                if archive:
                    raw=archive.extractfile(r['relative_path']).read()
                else:
                    path=(a.image_root/r['relative_path']).resolve(strict=True)
                    if not path.is_relative_to(a.image_root.resolve()):raise ValueError('Image path escape')
                    raw=path.read_bytes()
                with verified_rgb(raw,r) as rgb:
                    tensor=e0_tensor(rgb).unsqueeze(0).to(a.device)
                with torch.no_grad():actual=model.encode_image(tensor).float().cpu().numpy()[0]
                expected=ref.features(r['cache_split'],[r['cache_row']])[0]
                metrics=compare_features(actual,expected)
                with torch.no_grad():
                    actual_score=float(head(torch.from_numpy(actual)).sigmoid().item())
                    cached_score=float(head(torch.from_numpy(expected)).sigmoid().item())
                delta=abs(actual_score-cached_score)
                results.append(dict(relative_path=r['relative_path'],label=r['label'],split=r['split'],
                    sha256=r['sha256'],**metrics,score_abs_error=delta,
                    score_tolerance_passed=delta<=1e-5,default_decision_matches=(actual_score>=.5)==(cached_score>=.5)))
        finally:
            if archive:archive.close()
        table(out/'feature_parity.csv',results)
        passed=all(r['passed'] and r['score_tolerance_passed'] and r['default_decision_matches'] for r in results)
        write(out/'summary.json',dict(status='passed' if passed else 'failed',n=len(results),
            max_abs_error=max(r['max_abs_error'] for r in results),mean_abs_error=float(np.mean([r['mean_abs_error'] for r in results])),
            min_cosine_similarity=min(r['cosine_similarity'] for r in results),device=a.device,dtype='float32',autocast=False,
            clip_sha256=sha(a.clip_weights),head_sha256=sha(ref.root/'best.pth'),
            manifest_sha256=sha(ref.root/'manifest.json'),script_sha256=sha(__file__),
            tolerances=dict(atol=1e-4,rtol=1e-4,cosine_min=.99999,score_atol=1e-5),
            tolerance_basis='Provisional cross-backend gate: 10x E0 within-CUDA batch check (1e-5); plus cosine and score/decision gates. Not evidence of backend equivalence. Do not relax after inspecting test performance.',
            new_features_saved=False))
        if not passed:raise SystemExit(2)
    except Exception as exc:
        write(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)));raise

if __name__=='__main__':main()
