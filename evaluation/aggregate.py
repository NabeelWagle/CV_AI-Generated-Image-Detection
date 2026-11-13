import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from .common import add_shared_arguments, load_settings, validate_run_name
from .constants import GENERATORS, CONDITIONS
from .metrics import metrics

parser=argparse.ArgumentParser()
add_shared_arguments(parser)
parser.add_argument('--run',required=True)
args=parser.parse_args()
validate_run_name(args.run)
settings=load_settings(args.config,args.workspace)
ROOT=settings['workspace']
directory=settings['output_root']/args.run/'full'
rows=[]
arrays={}
path_arrays={}
hash_arrays={}
for generator in GENERATORS:
    for condition in CONDITIONS:
        stem=f'{generator}__{condition}'
        with np.load(directory/(stem+'.npz'),allow_pickle=False) as data:
            labels,scores=data['y_true'],data['y_pred']
            arrays[(generator,condition)]=(labels,scores)
            path_arrays[(generator,condition)]=data['paths']
            hash_arrays[(generator,condition)]=data['source_sha256']
        result=json.loads((directory/(stem+'.json')).read_text())
        assert result['n']==len(labels)
        assert result['n_attempted']==(16000 if generator=='SD_v1.5' else 12000)
        assert result['n']+result['n_errors']==result['n_attempted']
        assert len(set(path_arrays[(generator,condition)]))==len(labels)
        rows.append(result)
    clean_labels,clean_scores=arrays[(generator,'clean')]
    clean_map={path:index for index,path in enumerate(path_arrays[(generator,'clean')])}
    for condition in CONDITIONS:
        labels,scores=arrays[(generator,condition)]
        paths=path_arrays[(generator,condition)]
        paired_indices=np.array([i for i,path in enumerate(paths) if path in clean_map])
        original_indices=np.array([clean_map[paths[i]] for i in paired_indices])
        assert np.array_equal(labels[paired_indices],clean_labels[original_indices])
        assert np.array_equal(hash_arrays[(generator,condition)][paired_indices],hash_arrays[(generator,'clean')][original_indices])
        original=metrics(clean_labels[original_indices],clean_scores[original_indices])
        perturbed=metrics(labels[paired_indices],scores[paired_indices])
        row=next(r for r in rows if r['generator']==generator and r['condition']==condition)
        row.update(n_paired=len(paired_indices),paired_clean_accuracy=original['accuracy'],paired_clean_auroc=original['auroc'],
                   accuracy_change_pp=100*(perturbed['accuracy']-original['accuracy']),auroc_change_pp=100*(perturbed['auroc']-original['auroc']))
with (directory/'metrics.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)

aggregates=[]
keys=['accuracy','precision','recall','f1','auroc','ap','real_accuracy','fake_accuracy','brier','ece15']
for condition in CONDITIONS:
    selected=[row for row in rows if row['condition']==condition]
    aggregates.append({'aggregation':'macro (equal weight per generator)','condition':condition,'n':sum(r['n'] for r in selected),'n_errors':sum(r['n_errors'] for r in selected),
                       **{key:float(np.mean([r[key] for r in selected])) for key in keys}})
    labels=np.concatenate([arrays[(g,condition)][0] for g in GENERATORS])
    scores=np.concatenate([arrays[(g,condition)][1] for g in GENERATORS])
    pooled=metrics(labels,scores)
    aggregates.append({'aggregation':'micro (all images pooled)','condition':condition,'n':pooled['n'],'n_errors':sum(r['n_errors'] for r in selected),**{key:pooled[key] for key in keys}})
with (directory/'aggregate.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(aggregates[0]))
    writer.writeheader();writer.writerows(aggregates)
clean_hashes=np.concatenate([hash_arrays[(g,'clean')] for g in GENERATORS])
summary={'run':args.run,'complete':True,'generators':8,'conditions':4,'manifest_entries':100000,'unique_image_ids':100000,
         'unique_clean_content_sha256':int(len(np.unique(clean_hashes))),'total_attempts':400000,'total_predictions':sum(r['n'] for r in rows),'total_errors':sum(r['n_errors'] for r in rows),
         'threshold':0.5,'classifier':'Official ProGAN-trained UFD head + frozen CLIP ViT-L/14',
         'training_performed':False,'calibration_performed':False,'source':json.loads(settings['data_provenance'].read_text(encoding='utf-8')),
         'augmentation_branch':'feat/augmentation-robustness','augmentation_commit':'fb167851df24761573bb89acba784634d0fef8ac',
         'aggregates':aggregates,'rows':rows}
(directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
palette=['#202b39','#2b7a78','#b07b34','#8f5656']
x=np.arange(8)
fig,axes=plt.subplots(1,2,figsize=(14,4.5))
for index,condition in enumerate(CONDITIONS):
    values=[next(row for row in rows if row['generator']==g and row['condition']==condition) for g in GENERATORS]
    axes[0].bar(x+(index-1.5)*0.2,[100*r['accuracy'] for r in values],0.2,label=condition,color=palette[index])
    axes[1].plot(x,[100*r['auroc'] for r in values],marker='o',label=condition,color=palette[index])
for axis,title,label in zip(axes,['UFD classification accuracy by generator','UFD AUROC by generator'],['Accuracy (%) at threshold 0.5','AUROC (%)']):
    axis.set_title(title);axis.set_xlabel('GenImage generator');axis.set_ylabel(label)
    axis.set_xticks(x,GENERATORS,rotation=35,ha='right');axis.set_ylim(0,102);axis.grid(axis='y',alpha=0.2)
axes[0].legend(fontsize=8,ncol=2)
fig.text(0.01,0.01,f'Source: Slurm evaluation ({args.run}) | GenImage val; augmentation branch fb16785 defaults | Errors audited; see metrics.csv for sample counts',fontsize=8)
fig.tight_layout(rect=(0,0.06,1,1));fig.savefig(directory/'robustness.png');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(14,4.5))
for index,condition in enumerate(CONDITIONS[1:]):
    values=[next(row for row in rows if row['generator']==g and row['condition']==condition) for g in GENERATORS]
    for axis,key in zip(axes,['accuracy_change_pp','auroc_change_pp']):
        axis.bar(x+(index-1)*0.25,[r[key] for r in values],0.25,label=condition,color=palette[index+1])
for axis,title,label in zip(axes,['Paired accuracy change after augmentation','Paired AUROC change after augmentation'],['Accuracy change (percentage points)','AUROC change (percentage points)']):
    axis.set_title(title);axis.set_xlabel('GenImage generator');axis.set_ylabel(label)
    axis.set_xticks(x,GENERATORS,rotation=35,ha='right');axis.axhline(0,color='gray',linewidth=1);axis.grid(axis='y',alpha=0.2)
axes[0].legend(fontsize=8)
fig.text(0.01,0.01,f'Source: Slurm evaluation ({args.run}) | Each change compares identical valid image IDs with clean scores | Negative = degradation',fontsize=8)
fig.tight_layout(rect=(0,0.06,1,1));fig.savefig(directory/'paired_robustness.png');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,5))
for generator in GENERATORS:
    labels,scores=arrays[(generator,'clean')]
    fpr,tpr,_=roc_curve(labels,scores)
    precision,recall,_=precision_recall_curve(labels,scores)
    axes[0].plot(fpr,tpr,label=generator)
    axes[1].plot(recall,precision,label=generator)
axes[0].plot([0,1],[0,1],linestyle='--',color='gray',linewidth=1)
axes[0].set(title='Clean val ROC curves',xlabel='False positive rate',ylabel='True positive rate')
axes[1].set(title='Clean val precision-recall curves',xlabel='Recall (AI-generated positive)',ylabel='Precision (AI-generated positive)')
for axis in axes:
    axis.set_xlim(0,1);axis.set_ylim(0,1.02);axis.grid(alpha=0.2)
axes[1].legend(fontsize=8)
fig.text(0.01,0.01,f'Source: Slurm evaluation ({args.run}) | Official UFD, full val | Curves use raw sigmoid scores; no threshold fitting',fontsize=8)
fig.tight_layout(rect=(0,0.05,1,1));fig.savefig(directory/'clean_roc_pr.png');plt.close(fig)

clean=next(r for r in aggregates if r['condition']=='clean' and r['aggregation'].startswith('macro'))
report=['# UFD pretrained model evaluation','',f'Run: {args.run}','',
        f"Completed 8 generators x 4 conditions: 400,000 attempts on 100,000 GenImage val image IDs; {summary['total_predictions']} valid predictions; {summary['total_errors']} audited augmentation/decode failures.",
        f"Clean images have {summary['unique_clean_content_sha256']} distinct content SHA256 values. Benchmark entries are retained as defined by each generator split; no silent content deduplication.",
        'Official ProGAN-trained classifier; frozen CLIP ViT-L/14. No classifier training, no training-set download, no calibration, no test-label threshold optimization.',
        'All experiments use threshold 0.5; AI-generated is positive class 1. Metrics in CSV and JSON are fractions, not percentages.',
        '',f"Clean macro accuracy: {100*clean['accuracy']:.2f}%; F1: {clean['f1']:.4f}; AUROC: {clean['auroc']:.4f}; AP: {clean['ap']:.4f}.",'',
        '## Robustness conditions','',
        '- clean: RGB, native resolution center crop 224, CLIP normalization.',
        '- jpeg_q65: branch default JPEG quality 65, 4:2:0 subsampling, applied before center crop.',
        '- resolution112: branch default square 112x112 bicubic downsample, restore original dimensions, then center crop. Images smaller than 112 on either axis are rejected by the branch and audited.',
        '- blur_sigma3: branch default Pillow GaussianBlur radius 3, then center crop (not SciPy blur).',
        '- Exact branch: feat/augmentation-robustness, commit fb167851df24761573bb89acba784634d0fef8ac. Corruption.apply is called directly from unmodified source.',
        '- No test-time augmentation averaging. Each condition is a separate evaluation of the same fixed images.',
        '- Original images are unchanged; transformations are generated deterministically while loading. PNG contact sheets show one real and one fake sample per generator.',
        '', '## Interpretation and limitations','',
        '- Raw sigmoid scores are uncalibrated. Brier score and 15-bin ECE are reported; do not describe raw values as validated correctness probabilities.',
        '- Macro averages weight generators equally. Micro averages pool valid examples; original SD v1.5 has 8,000 images per class, others have 6,000. Resolution rejects can change counts; n/n_errors and class counts are explicit.',
        '- accuracy_change_pp and auroc_change_pp compare the same valid image IDs with their clean counterparts; paired clean scores avoid treating rejected small images as a change in detector performance.',
        '- This is the official pretrained reference, not the proposed SD v1.4-trained classifier.',
        '- The val split is used as the held-out test split in this project; no split was used to select model parameters or thresholds.',
        '- Public HF mirror: jzousz/GenImage, pinned revision '+summary['source']['revision']+'. Archive SHA256 is checked by evaluation.prepare; each image CRC is checked during inference. Historical original-index comparisons are recorded separately in the handoff.',
        '- Workspace and asset paths are supplied by each user; no other student directory is required.',
        '', '## Reproduction','',
        'Environment and code fingerprints are recorded in each generator configuration; select your own evaluation environment.',
        'Per-image scores and exact archive paths: <generator>__<condition>.npz; metrics: metrics.csv; summaries: aggregate.csv and summary.json.',
        'Submit: sbatch --gres=gpu:2 --cpus-per-task=16 --mem=96G jobs/evaluate.sbatch parallel. This runs within one Slurm job, with four generators sequentially on each of two allocated GPUs; the queue permits only one running GPU job per user.',
        'Completed scores with matching configuration signatures are resumed safely. Single-GPU sequential alternative: sbatch jobs/evaluate.sbatch all.',
        'Run python -m evaluation.aggregate --run RUN_ID after all eight generators finish, with the same config/workspace.',
        'Data/model provenance is in the configured workspace manifests/ and weights/ directories.']
(directory/'REPORT.md').write_text('\n'.join(report)+'\n')
print('FULL_EVALUATION_COMPLETE',json.dumps(aggregates),flush=True)
