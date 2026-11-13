"""Opt-in real-data parity check; not part of the Pillow-only unit suite."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import torch
from augmentation.pipeline import Source, iter_processed
from .common import add_shared_arguments, load_settings
from .constants import GENERATORS, CORRUPTIONS
from .evaluate import ArchiveDataset

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_shared_arguments(parser)
    args=parser.parse_args()
    settings=load_settings(args.config,args.workspace)
    records=[json.loads(line) for line in settings['manifest'].read_text(encoding='utf-8').splitlines()]
    selected=[next(r for r in records if r['generator']==generator and r['label']==label)
              for generator in GENERATORS for label in (0,1)]
    cache=settings['workspace']/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    checked=0
    with tempfile.TemporaryDirectory(prefix='adapter-parity-',dir=cache) as temporary:
        split=Path(temporary)/'val'
        (split/'ai').mkdir(parents=True);(split/'nature').mkdir()
        with zipfile.ZipFile(settings['archive']) as archive:
            for index,row in enumerate(selected):
                label='ai' if row['label'] else 'nature'
                path=split/label/(f'{index}_'+Path(row['path']).name)
                raw=archive.read(row['path']);path.write_bytes(raw)
                for condition,corruption in CORRUPTIONS.items():
                    dataset=ArchiveDataset([row],condition,settings['archive'])
                    try:
                        tensor,target,position,error,digest=dataset[0]
                        reference=next(iter(iter_processed([Source(row['generator'],'val',split)],corruption)))
                        assert digest==reference.sha256==hashlib.sha256(raw).hexdigest()
                        assert target==row['label'] and position==0
                        assert bool(error)==(reference.status!='ok')
                        if not error:
                            try:
                                assert torch.equal(tensor,dataset.transform(reference.image))
                            finally:
                                reference.image.close()
                        checked+=1
                    finally:
                        if dataset.archive:
                            dataset.archive.close()
                path.unlink()
    print('BRANCH_ADAPTER_PARITY_PASSED',checked,flush=True)

if __name__=='__main__':
    main()
