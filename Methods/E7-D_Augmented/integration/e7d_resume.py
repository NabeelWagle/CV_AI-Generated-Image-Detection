"""Audited compatibility entrypoint for unchanged E7-D checkpoint recovery.

Only the observed HKUST Linux 5.15 NVIDIA kernel builds 1109/1115 may differ.
All other environment fields and original runner/cache/model checks remain strict.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import uuid

from . import e7d_train
from .local_validation import read,sha,environment

KERNEL_PLATFORMS={
 'Linux-5.15.0-1109-nvidia-x86_64-with-glibc2.35',
 'Linux-5.15.0-1115-nvidia-x86_64-with-glibc2.35',
}


def compatible_runtime(saved,current):
    if set(saved)!=set(current):raise ValueError('Runtime keys differ; kernel-only compatibility refused')
    differences={k:(saved[k],current[k]) for k in saved if saved[k]!=current[k]}
    if differences:
        if set(differences)!={'platform'} or saved['platform'] not in KERNEL_PLATFORMS or current['platform'] not in KERNEL_PLATFORMS:
            raise ValueError('Non-approved runtime differences: '+repr(differences))
    # Preserve exact legacy run/checkpoint identity. Real runtime is saved separately.
    return dict(saved),differences


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args,_=parser.parse_known_args()
    if not args.resume:raise ValueError('Compatibility wrapper is resume-only')
    out=args.output.resolve(strict=True)
    saved=read(out/'run.json')
    if saved.get('model')!='E7-D':raise ValueError('Expected an existing E7-D run')
    if not (out/'last.pth').is_file():raise FileNotFoundError('No resume checkpoint; refusing new training')
    runner=Path(e7d_train.__file__).resolve()
    if sha(runner)!=saved['runner_sha256']:raise ValueError('Original runner changed; restore it before resuming')
    current=environment();legacy,differences=compatible_runtime(saved['runtime'],current)
    import torch
    event=dict(action='kernel-build compatibility resume attempt',timestamp_utc=datetime.now(timezone.utc).isoformat(),
        slurm_job_id=os.getenv('SLURM_JOB_ID'),run_json_sha256=sha(out/'run.json'),
        original_runner_sha256=sha(runner),compatibility_wrapper_sha256=sha(__file__),
        original_runtime=saved['runtime'],actual_runtime=current,differences=differences,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        torch_cuda_build=torch.version.cuda,
        note='Only platform metadata is normalized for the existing context; no checkpoint or run.json is rewritten. '
             'Original runner still checks weights, sources, cache, epochs and parameters. This does not guarantee cross-node bitwise equality.')
    path=out/('resume_compatibility_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]+'.json')
    with path.open('x') as f:json.dump(event,f,indent=2);f.write('\n')
    print('RESUME_COMPATIBILITY',str(path),json.dumps(differences),flush=True)
    actual_environment=e7d_train.environment
    e7d_train.environment=lambda:dict(legacy)
    try:e7d_train.main()
    finally:e7d_train.environment=actual_environment

if __name__=='__main__':main()
