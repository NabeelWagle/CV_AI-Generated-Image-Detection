"""Frozen official UFD evaluation on the complete public GenImage val mirror.

No training, threshold fitting, or test-label-based parameter selection.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import warnings
import zipfile

import numpy as np
import PIL
from PIL import Image, ImageDraw, features as pil_features
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from .common import REPO_ROOT, add_shared_arguments, load_settings, validate_run_name, canonical_configuration
from .constants import GENERATORS, CONDITIONS, CORRUPTIONS, MEAN, STD
from .metrics import metrics

BRANCH_SOURCE = REPO_ROOT
BRANCH_COMMIT = 'fb167851df24761573bb89acba784634d0fef8ac'

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8*1024*1024):
            h.update(chunk)
    return h.hexdigest()

def perturb(image, condition):
    # Invoke the exact user-selected branch implementation, without rewriting it.
    return CORRUPTIONS[condition].apply(image)

class ArchiveDataset(Dataset):
    def __init__(self, records, condition, archive_path):
        self.records = records
        self.condition = condition
        self.archive_path = Path(archive_path)
        self.archive = None
        self.transform = transforms.Compose([transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.archive_path)
        row = self.records[index]
        digest = ''
        try:
            # ZipFile validates each entry's CRC while reading it to completion.
            with self.archive.open(row['path']) as stream:
                raw = stream.read()
            digest = hashlib.sha256(raw).hexdigest()
            with warnings.catch_warnings():
                warnings.simplefilter('error',Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as source:
                    if source.format not in {'JPEG','PNG','WEBP','BMP','TIFF'}:
                        raise ValueError('Unsupported decoded format')
                    if getattr(source,'n_frames',1)!=1:
                        raise ValueError('Animated/multipage inputs require an explicit policy')
                    with source.convert('RGB') as rgb:
                        with perturb(rgb,self.condition) as processed:
                            tensor = self.transform(processed)
            return tensor,row['label'],index,'',digest
        except (OSError,ValueError,zipfile.BadZipFile,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
            # Preserve branch failure semantics: audit errors, no replacement or
            # silent resize-target adjustment. Dummy tensors never enter the model.
            return torch.zeros((3,224,224)),row['label'],index,f'{type(exc).__name__}: {exc}',digest


def atomic_json(path,value):
    temporary = path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    temporary.replace(path)

def make_gallery(records, destination, archive_path):
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for label in (0,1):
            record = next(r for r in records if r['label']==label)
            with Image.open(io.BytesIO(archive.read(record['path']))) as source:
                image = source.convert('RGB')
            canvas = Image.new('RGB',(4*256,288),'white')
            draw = ImageDraw.Draw(canvas)
            for index,condition in enumerate(CONDITIONS):
                try:
                    with perturb(image,condition) as example:
                        example.thumbnail((256,256))
                        canvas.paste(example,(index*256+(256-example.width)//2,(256-example.height)//2))
                except ValueError as exc:
                    draw.text((index*256+6,120),'Rejected: '+str(exc)[:26],fill='black')
                draw.text((index*256+6,264),condition,fill='black')
            generator = record['generator']
            canvas.save(destination/f'{generator}_{label}.png')
            atomic_json(destination/f'{generator}_{label}.json',record)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generator',choices=GENERATORS,required=True)
    add_shared_arguments(parser)
    parser.add_argument('--ufd-root',type=Path)
    parser.add_argument('--run',required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args()
    validate_run_name(args.run)
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive and workers non-negative')
    settings = load_settings(args.config, args.workspace, args.ufd_root)
    ROOT = settings['workspace']
    UPSTREAM = settings['ufd_root']
    if not (UPSTREAM/'models/clip/clip.py').is_file():
        raise FileNotFoundError('Official UFD source missing; set --ufd-root or UFD_ROOT')
    for key in ('archive','manifest','head_checkpoint','clip_checkpoint','model_provenance'):
        if not settings[key].is_file():
            raise FileNotFoundError(f"{key} missing: run python -m evaluation.prepare first")
    for key,expected in [('head_checkpoint',settings['spec']['head_sha256']),('clip_checkpoint',settings['spec']['clip_sha256'])]:
        if sha256(settings[key]) != expected:
            raise ValueError(f'Official reference checkpoint hash mismatch: {key}')
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: execute through Slurm GPU allocation')
    all_records = [json.loads(line) for line in settings['manifest'].read_text(encoding='utf-8').splitlines()]
    records = [r for r in all_records if r['generator']==args.generator]
    if args.smoke:
        selected = []
        for label in (0,1):
            selected.extend([r for r in records if r['label']==label][:16])
        records = selected
    if not records or {r['label'] for r in records}!={0,1}:
        raise RuntimeError('Empty or incomplete generator split')
    output = settings['output_root']/args.run/('smoke' if args.smoke else 'full')
    output.mkdir(parents=True,exist_ok=True)
    checkpoint = settings['head_checkpoint']
    configuration = {'run':args.run,'generator':args.generator,'smoke':args.smoke,'n':len(records),
                     'batch_size':args.batch_size,'workers':args.workers,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'precision':'fp32; TF32 disabled',
                     'head_sha256':sha256(checkpoint),'manifest_sha256':sha256(settings['manifest']),
                     'upstream_clip_source_sha256':{name:sha256(UPSTREAM/'models/clip'/name) for name in ('clip.py','model.py','__init__.py')},
                     'script_sha256':sha256(__file__),'support_module_sha256':{name:sha256(Path(__file__).with_name(name)) for name in ('common.py','constants.py','metrics.py')},'model_provenance':json.loads(settings['model_provenance'].read_text(encoding='utf-8')),
                     'augmentation_branch':'feat/augmentation-robustness','augmentation_commit':BRANCH_COMMIT,
                     'augmentation_module_sha256':sha256(BRANCH_SOURCE/'augmentation/image_augmentations.py'),
                     'augmentation_pipeline_sha256':sha256(BRANCH_SOURCE/'augmentation/pipeline.py'),
                     'pillow_version':PIL.__version__,'jpeg_codec':pil_features.version('jpg'),
                     'preprocess':'RGB, native resolution CenterCrop(224), CLIP normalization; NO resize before crop',
                     'threshold':0.5,'training':False,'test_time_augmentation_averaging':False,
                     'augmentations':{name:corruption.parameters() for name,corruption in CORRUPTIONS.items()},
                     'error_policy':'Audit failures without replacement; matched-clean metrics are reported for each condition.'}
    configuration = canonical_configuration(configuration)
    signature = hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    config_path = output/f'{args.generator}_config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != configuration:
        raise ValueError('Run configuration changed; use a new --run name')
    atomic_json(config_path,configuration)
    print('CONFIG',json.dumps(configuration),flush=True)

    # Import only the unmodified upstream CLIP module; the classifier matches UFD.
    sys.path.insert(0,str(UPSTREAM/'models'))
    from clip import clip
    backbone,_ = clip.load(str(settings['clip_checkpoint']),device='cpu')
    head = nn.Linear(768,1)
    head.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    backbone = backbone.eval().cuda()
    head = head.eval().cuda()
    for parameter in list(backbone.parameters())+list(head.parameters()):
        parameter.requires_grad_(False)
    make_gallery(records,output/'augmentation_examples',settings['archive'])
    for condition in CONDITIONS:
        score_path = output/f'{args.generator}__{condition}.npz'
        metric_path = output/f'{args.generator}__{condition}.json'
        error_path = output/f'{args.generator}__{condition}.errors.jsonl'
        if score_path.exists() and metric_path.exists() and error_path.exists():
            with np.load(score_path,allow_pickle=False) as old:
                if str(old['signature']) != signature:
                    raise RuntimeError(f'Existing scores belong to a different configuration: {score_path}')
            print('ALREADY_COMPLETE',score_path,flush=True)
            continue
        dataset = ArchiveDataset(records,condition,settings['archive'])
        loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True,persistent_workers=args.workers>0)
        probabilities,labels,valid_indices,source_hashes,failures = [],[],[],[],[]
        start = time.monotonic()
        with torch.inference_mode():
            for index,(images,target,indices,errors,digests) in enumerate(loader):
                mask = torch.tensor([not error for error in errors],dtype=torch.bool)
                for position,error in enumerate(errors):
                    record = records[int(indices[position])]
                    if error:
                        failures.append(dict(record,condition=condition,error=error,source_sha256=digests[position]))
                    else:
                        source_hashes.append(digests[position])
                if mask.any():
                    features = backbone.encode_image(images[mask].cuda(non_blocking=True))
                    scores = head(features).sigmoid().flatten()
                    probabilities.append(scores.cpu().numpy())
                    labels.append(target[mask].numpy())
                    valid_indices.extend(indices[mask].tolist())
                if index%20==0:
                    print(f'{args.generator} {condition} batch {index+1}/{len(loader)} elapsed={time.monotonic()-start:.1f}s',flush=True)
        error_path.write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in failures),encoding='utf-8')
        if not probabilities:
            raise RuntimeError(f'All images failed for {condition}; inspect {error_path}')
        scores = np.concatenate(probabilities)
        truth = np.concatenate(labels).astype(np.int8)
        if not np.array_equal(truth,np.array([records[i]['label'] for i in valid_indices])):
            raise RuntimeError('Score order differs from manifest')
        assert len(truth)+len(failures)==len(records)
        valid_records = [records[i] for i in valid_indices]
        paths = [r['path'] for r in valid_records]
        stable_ids = [f"{r['generator']}/val/{r['path'].split('/',2)[2]}" for r in valid_records]
        temporary = score_path.with_suffix('.partial.npz')
        np.savez_compressed(temporary,y_true=truth,y_pred=scores,paths=np.array(paths),image_ids=np.array(stable_ids),
                            source_sha256=np.array(source_hashes),indices=np.array(valid_indices),signature=np.array(signature))
        temporary.replace(score_path)
        result = dict(generator=args.generator,condition=condition,n_attempted=len(records),n_errors=len(failures),
                      elapsed_seconds=time.monotonic()-start,**metrics(truth,scores))
        atomic_json(metric_path,result)
        print('RESULT',json.dumps(result),flush=True)

if __name__ == '__main__':
    main()
