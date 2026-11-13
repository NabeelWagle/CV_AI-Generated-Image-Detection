"""Prepare/check the fixed public val archive and official reference weights.

Downloads happen only with explicit --download-data/--download-models flags.
Existing files are verified; mismatches are never silently overwritten.
"""
import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import subprocess
import urllib.request
import zipfile

from .common import add_shared_arguments, load_settings, sha256

MAPPING = {'adm_imagenet':'ADM','biggan_imagenet':'BigGAN','sdv4_imagenet':'SD_v1.4',
           'sdv5_imagenet':'SD_v1.5','wukong_imagenet':'Wukong','vqdm_imagenet':'VQDM',
           'midjourney_imagenet':'Midjourney','glide_imagenet':'GLIDE'}

def collect_records(archive, require_full=True):
    records=[]
    with zipfile.ZipFile(archive) as data:
        for entry in data.infolist():
            if entry.is_dir():
                continue
            parts=PurePosixPath(entry.filename).parts
            if (len(parts)!=4 or parts[0]!='test' or parts[1] not in MAPPING
                    or parts[2] not in ('nature','ai') or '..' in parts
                    or PurePosixPath(entry.filename).suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.webp')):
                raise ValueError(f'Unexpected val archive entry: {entry.filename}')
            records.append({'path':entry.filename,'generator':MAPPING[parts[1]],'label':int(parts[2]=='ai'),
                            'size':entry.file_size,'crc32':entry.CRC})
    records.sort(key=lambda row:(row['generator'],row['label'],row['path']))
    if len({r['path'] for r in records})!=len(records):
        raise ValueError('Duplicate archive names')
    counts=Counter((r['generator'],r['label']) for r in records)
    if require_full:
        for generator in MAPPING.values():
            expected=8000 if generator=='SD_v1.5' else 6000
            if any(counts[(generator,label)]!=expected for label in (0,1)):
                raise ValueError(f'Incomplete official val group: {generator}')
    return records,counts

def fetch_checked(path,url,expected,download):
    path=Path(path)
    if not path.is_file():
        if not download:
            raise FileNotFoundError(f'{path.name} missing; explicitly enable the corresponding download flag')
        path.parent.mkdir(parents=True,exist_ok=True)
        partial=path.with_suffix(path.suffix+'.partial')
        subprocess.run(['curl','--fail','--location','--retry','5','--retry-delay','5','--continue-at','-',
                        '--output',str(partial),url],check=True)
        if sha256(partial)!=expected:
            raise ValueError(f'Checksum mismatch for {path.name}; partial file retained, final file unchanged')
        partial.replace(path)
    if sha256(path)!=expected:
        raise ValueError(f'Checksum mismatch for existing {path.name}; not overwritten')
    return path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_shared_arguments(parser)
    parser.add_argument('--download-data',action='store_true')
    parser.add_argument('--download-models',action='store_true')
    args=parser.parse_args()
    settings=load_settings(args.config,args.workspace)
    spec=settings['spec']
    url=f"https://huggingface.co/datasets/jzousz/GenImage/resolve/{spec['data_revision']}/genimage_test.zip?download=true"
    fetch_checked(settings['archive'],url,spec['data_sha256'],args.download_data)
    records,counts=collect_records(settings['archive'])
    settings['manifest'].parent.mkdir(parents=True,exist_ok=True)
    manifest=''.join(json.dumps(r,sort_keys=True)+'\n' for r in records)
    if settings['manifest'].exists() and settings['manifest'].read_text(encoding='utf-8')!=manifest:
        raise ValueError('Existing manifest differs; use a separate workspace instead of overwriting it')
    settings['manifest'].write_text(manifest,encoding='utf-8',newline='\n')
    provenance={'source':url,'mirror':'jzousz/GenImage','revision':spec['data_revision'],'sha256':spec['data_sha256'],
                'sha256_verified':True,'bytes':settings['archive'].stat().st_size,'split':'val (mirror folder: test)',
                'images':len(records),'training_images':0,'original_dataset':'https://github.com/GenImage-Dataset/GenImage',
                'counts':{f'{g}/{label}':n for (g,label),n in sorted(counts.items())}}
    settings['data_provenance'].write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    head_url='https://raw.githubusercontent.com/Yuheng-Li/UniversalFakeDetect/main/pretrained_weights/fc_weights.pth'
    clip_url=f"https://openaipublic.azureedge.net/clip/models/{spec['clip_sha256']}/ViT-L-14.pt"
    fetch_checked(settings['head_checkpoint'],head_url,spec['head_sha256'],args.download_models)
    fetch_checked(settings['clip_checkpoint'],clip_url,spec['clip_sha256'],args.download_models)
    models={'head_source':head_url,'head_sha256':spec['head_sha256'],'clip_source':clip_url,
            'backbone_sha256':spec['clip_sha256'],'training_domain':'ProGAN (official released head)','weights_updated':False}
    # Existing historical provenance is kept if the official hashes match.
    if settings['model_provenance'].exists():
        previous=json.loads(settings['model_provenance'].read_text(encoding='utf-8'))
        if previous.get('head_sha256')!=spec['head_sha256'] or previous.get('backbone_sha256')!=spec['clip_sha256']:
            raise ValueError('Model provenance conflicts with official reference hashes')
    else:
        settings['model_provenance'].parent.mkdir(parents=True,exist_ok=True)
        settings['model_provenance'].write_text(json.dumps(models,indent=2)+'\n',encoding='utf-8')
    print('DATA_AND_OFFICIAL_WEIGHTS_READY',len(records),'val IDs',sha256(settings['manifest']),flush=True)

if __name__=='__main__':
    main()
