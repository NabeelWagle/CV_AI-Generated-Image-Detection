"""Bounded local E0 validation. No downloads, SSH, training, or image exports."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib.util
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import sys
import tarfile
import tempfile
import warnings

import numpy as np
from PIL import Image

from augmentation.pipeline import Corruption
from integration.online_training import e0_tensor

CONDITIONS = [Corruption(), Corruption('jpeg', quality=65, subsampling=2),
              Corruption('resolution', size=112), Corruption('blur', sigma=3)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def table(path, rows):
    if not rows:
        raise ValueError('Empty result table')
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def environment():
    import torch
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  mps_built=torch.backends.mps.is_built(), mps_available=torch.backends.mps.is_available(),
                  cuda_available=torch.cuda.is_available())
    for name in ['torch','torchvision','numpy','Pillow','ftfy','regex','tqdm','scikit-learn','matplotlib']:
        try: result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: result[name] = None
    return result


def relative(row, root):
    rel = Path(row['path']).relative_to(root)
    if not rel.parts or '..' in rel.parts or '\n' in str(rel) or '\r' in str(rel):
        raise ValueError('Unsafe source-relative path')
    if type(row['label']) is not int or row['label'] not in (0,1):
        raise ValueError('Invalid label')
    if rel.parent.name != ('ai' if row['label'] else 'nature'):
        raise ValueError('Class folder and label differ')
    return rel.as_posix()


def select_balanced(rows, per_class, seed, split, root, excluded):
    """Hash-ranked sample, independent of enumeration order, with content dedup."""
    result = []
    for label in (0,1):
        candidates = [(i,r) for i,r in enumerate(rows) if r['label'] == label]
        candidates.sort(key=lambda pair: (identity([seed,split,relative(pair[1],root)]), relative(pair[1],root)))
        chosen = 0
        for i,r in candidates:
            if r['pixel_sha256'] in excluded:
                continue
            rel = relative(r,root)
            result.append(dict(image_id='SD_v1.4/'+split+'/'+rel, relative_path=rel,
                original_path=r['path'], label=label, split=split, generator='SD_v1.4',
                sha256=r['sha256'], pixel_sha256=r['pixel_sha256'], seed=seed,
                cache_split=split, cache_row=i))
            excluded.add(r['pixel_sha256']); chosen += 1
            if chosen == per_class: break
        if chosen != per_class: raise ValueError('Insufficient disjoint samples')
    return result


class Reference:
    def __init__(self, baseline):
        self.root = Path(baseline).resolve(strict=True)
        self.config = read(self.root/'config.json')
        self.binding = read(self.root/'identity.json')
        if sha(self.root/'manifest.json') != self.binding['manifest_sha256']:
            raise ValueError('Development manifest identity mismatch')
        self.dev = read(self.root/'manifest.json')
        self.tests = read(self.root/'test_manifest.json')['rows']
        self.examples = read(self.root/'example_manifest.json')
        self.verified = set()

    def rows(self, split):
        return self.tests[split[5:]] if split.startswith('test_') else self.dev[split]

    def features(self, split, indices):
        rows = self.rows(split)
        base = self.root/'features'/split
        index = read(base/'index.json')
        if (index['n'] != len(rows) or index['rows_sha256'] != identity(rows)
            or index['binding'] != identity({'rows': rows, 'context': self.binding['manifest_sha256']+self.binding['clip_sha256']})):
            raise ValueError('Cache identity mismatch')
        if any(type(i) is not int or not 0 <= i < len(rows) for i in indices):
            raise ValueError('Invalid cache row')
        output = np.empty((len(indices),768),np.float32)
        cursor = 0
        for part in index['chunks']:
            if Path(part['file']).name != part['file'] or part['start'] != cursor or part['end'] <= cursor:
                raise ValueError('Unsafe/noncontiguous cache chunk')
            cursor = part['end']
            selected = [(j,i-part['start']) for j,i in enumerate(indices) if part['start'] <= i < part['end']]
            if not selected: continue
            p = base/part['file']
            if p not in self.verified:
                if sha(p) != part['sha256']: raise ValueError('Feature chunk hash mismatch')
                self.verified.add(p)
            values = np.load(p,mmap_mode='r',allow_pickle=False)
            if values.shape != (part['end']-part['start'],768) or values.dtype != np.float32:
                raise ValueError('Invalid feature format')
            for j,i in selected: output[j] = values[i]
        if cursor != len(rows) or not np.isfinite(output).all(): raise ValueError('Invalid/incomplete cache')
        return output


@contextmanager
def original_data(ref):
    """Load hash-verified preprocessing only; never execute a teammate CLI."""
    saved = {name:sys.modules.get(name) for name in ('common',)}
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        for name in ('common','data'):
            p = ref.root/'code_snapshot'/f'{name}.py'
            if sha(p) != ref.binding['code'][p.name]: raise ValueError('Source snapshot hash mismatch')
            spec = importlib.util.spec_from_file_location('common' if name=='common' else '_e0_original_data',p)
            module = importlib.util.module_from_spec(spec)
            if name=='common': sys.modules['common'] = module
            spec.loader.exec_module(module)
        yield module
    finally:
        for name,value in saved.items():
            if value is None: sys.modules.pop(name,None)
            else: sys.modules[name] = value
        sys.dont_write_bytecode = old


def prepare(ref,out,seed):
    # Explicitly exclude ALL held-out development and audited test content.
    excluded = {r['pixel_sha256'] for split in ('validation','calibration') for r in ref.dev[split]}
    excluded.update(r['pixel_sha256'] for rows in ref.tests.values() for r in rows)
    train = select_balanced(ref.dev['train'],400,seed,'train',Path(ref.config['data_root']),excluded)
    excluded_val = {r['pixel_sha256'] for split in ('train','calibration') for r in ref.dev[split]}
    excluded_val.update(r['pixel_sha256'] for rows in ref.tests.values() for r in rows)
    val = select_balanced(ref.dev['validation'],100,seed,'validation',Path(ref.config['data_root']),excluded_val)
    selected = train+val
    # Verify every selected cache row is available without generating new features.
    for split,group in [('train',train),('validation',val)]:
        ref.features(split,[r['cache_row'] for r in group])
    write(out/'selection.json',dict(seed=seed,selection='sha256-ranked per split and class',
        manifest_sha256=sha(ref.root/'manifest.json'),test_manifest_sha256=sha(ref.root/'test_manifest.json'),
        rows=selected,training_images=800,validation_images=200,images_copied=False))
    with (out/'transfer_files.txt').open('x') as f:
        f.write(''.join(r['relative_path']+'\n' for r in selected))
    return {'train':800,'validation':200,'training_class_counts':{'nature':400,'ai':400},
            'validation_class_counts':{'nature':100,'ai':100},'selected_cache_rows_verified':1000}


def audit(ref,out):
    import torch
    archive = ref.root/'fixed_examples_48.tar.gz'
    initial = sha(archive)
    rows = []; clean_parity = []; samples = []
    with tarfile.open(archive) as tar, original_data(ref) as original, tempfile.TemporaryDirectory() as tmp:
        members = {m.name:m for m in tar.getmembers() if m.isfile()}
        for generator, group in ref.examples.items():
            look = {r['path']:(i,r) for i,r in enumerate(ref.tests[generator])}
            for record in group:
                index, audited = look[record['path']]
                if record != audited: raise ValueError('Example differs from audited test row')
                rel = relative(record,Path(ref.config['data_root']))
                member = members[rel]
                if member.size > 50*1024*1024: raise ValueError('Unexpectedly large example')
                raw = tar.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != record['sha256']: raise ValueError('Example hash mismatch')
                with Image.open(io.BytesIO(raw)) as source:
                    with source.convert('RGB') as rgb:
                        pixel = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                        if pixel != record['pixel_sha256']: raise ValueError('Pixel hash mismatch')
                        # Temporary ORIGINAL only, for the exact teammate ImageRows implementation.
                        p = Path(tmp)/'original.img'; p.write_bytes(raw)
                        expected = original.ImageRows([{**record,'path':str(p)}])[0]
                        actual = e0_tensor(rgb)
                        maximum = float((expected-actual).abs().max())
                        clean_parity.append({'image_id':generator+'/test/'+rel,'tensor_max_abs_error':maximum})
                        for c in CONDITIONS:
                            item = dict(image_id=generator+'/test/'+rel,generator=generator,label=record['label'],
                                split='test',sha256=record['sha256'],condition=c.name,
                                parameters=json.dumps(c.parameters(),sort_keys=True),width=rgb.width,height=rgb.height,
                                status='ok',error='')
                            try:
                                with c.apply(rgb) as transformed:
                                    tensor=e0_tensor(transformed)
                                    if tensor.shape != (3,224,224) or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                                        raise ValueError('Invalid preprocessed tensor')
                            except (ValueError,OSError) as exc:
                                item.update(status='failed',error=str(exc))
                            rows.append(item)
                samples.append((generator,index,record))
    if sha(archive) != initial: raise ValueError('Original archive changed')
    table(out/'augmentation_checks.csv',rows)
    table(out/'preprocessing_parity.csv',clean_parity)
    # Actual trained E0 head, original cached features, historical prediction scores.
    threshold = read(ref.root/'threshold.json')
    if sha(ref.root/'best.pth') != threshold['checkpoint_sha256']: raise ValueError('Head hash mismatch')
    if sha(ref.root/'predictions.csv') != read(ref.root/'completed.json')['predictions_sha256']:
        raise ValueError('Historical predictions changed')
    wanted = {(g,r['path']) for g,i,r in samples}
    with (ref.root/'predictions.csv').open() as f:
        historical={(r['source'],r['image_path']):r for r in csv.DictReader(f) if (r['source'],r['image_path']) in wanted}
    head=torch.nn.Linear(768,1);head.load_state_dict(torch.load(ref.root/'best.pth',map_location='cpu',weights_only=True));head.eval()
    score_rows=[]
    for g,i,r in samples:
        feature=ref.features('test_'+g,[i])
        with torch.no_grad(): score=float(head(torch.from_numpy(feature)).sigmoid().item())
        old=historical[g,r['path']]
        if int(old['true_label']) != r['label']: raise ValueError('Prediction label mismatch')
        score_rows.append(dict(generator=g,image_path=r['path'],label=r['label'],score=score,
            reference_score=float(old['p_ai']),absolute_error=abs(score-float(old['p_ai'])),
            default_decision_matches=(score>=.5)==(float(old['p_ai'])>=.5),
            calibrated_decision_matches=(score>=threshold['threshold'])==(float(old['p_ai'])>=threshold['threshold'])))
    table(out/'cached_head_parity.csv',score_rows)
    maxerr=max(r['absolute_error'] for r in score_rows)
    return dict(real_test_images=len(samples),training_images_available_in_archive=0,
        augmentation_attempts=len(rows),augmentation_successes=sum(r['status']=='ok' for r in rows),
        failures=[r for r in rows if r['status']!='ok'],original_archive_unchanged=True,
        preprocessing_tensor_max_abs_error=max(r['tensor_max_abs_error'] for r in clean_parity),
        cached_head_max_abs_score_error=maxerr,cached_head_score_atol=1e-6,
        cached_head_parity_passed=maxerr<=1e-6 and all(r['default_decision_matches'] and r['calibrated_decision_matches'] for r in score_rows),
        encoder_feature_parity='NOT RUN: exact UFD source, CLIP weights and dependencies unavailable',
        augmented_images_saved=False,new_features_saved=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();ref=Reference(a.baseline);out=a.output.resolve()
    if out.is_relative_to(ref.root) or ref.root.is_relative_to(out): raise ValueError('Output overlaps reference')
    out.mkdir(parents=True,exist_ok=False)
    write(out/'environment.json',environment())
    try:
        prepared=prepare(ref,out,a.seed);result=audit(ref,out)
        write(out/'summary.json',dict(selection=prepared,validation=result,
            manifest_sha256=sha(ref.root/'manifest.json'),clip_sha256=ref.binding['clip_sha256'],
            script_sha256=sha(__file__),online_training_sha256=sha(Path(__file__).with_name('online_training.py')),
            augmentation_sha256=sha(Path(__file__).parents[1]/'augmentation/image_augmentations.py'),
            status='partial; real encoder and pilot blocked'))
        print(json.dumps(dict(selection=prepared,validation=result),indent=2))
    except Exception as exc:
        write(out/'failure.json',dict(type=type(exc).__name__,error=str(exc)))
        raise

if __name__=='__main__':main()
