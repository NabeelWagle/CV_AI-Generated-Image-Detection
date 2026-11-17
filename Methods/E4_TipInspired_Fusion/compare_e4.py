#!/usr/bin/env python3
"""Read-only E0/E4 verification and comparison; no torch or GPU required."""
import argparse
import csv
from pathlib import Path

import numpy as np

from common import SOURCES, identity, read_json, save_json, sha
from export_results import verify_results
from metrics import metrics
from reporting import pyplot, write_csv
from result_checks import close, inspect_seed


def compare(e0, e4, output):
    e0, e4, out = Path(e0), Path(e4), Path(output)
    if out.exists():
        raise FileExistsError('Choose a new comparison output directory.')
    verify_results(e4)
    locked = read_json(e4 / 'models_locked.json')
    if (locked['manifest_sha256'] != sha(e0 / 'manifest.json')
            or locked['test_manifest_sha256'] != sha(e0 / 'test_manifest.json')
            or sha(e0 / 'best.pth') != sha(e4 / 'original_head.pth')):
        raise ValueError('E4 does not reuse the supplied first-round data and classifier.')
    baseline_binding = read_json(e4 / 'identity.json')['baseline_files']
    for name in ('predictions.csv','threshold.json','example_manifest.json'):
        if sha(e0 / name) != baseline_binding[name]:
            raise ValueError(f'E0 comparison input differs from the fixed reference: {name}')
    original, fingerprint = inspect_seed(e0, 'E0', 42)
    fused, other_fingerprint = inspect_seed(e4, 'E4', 42)
    if fingerprint != other_fingerprint:
        raise ValueError('Test images, labels or order differ.')
    protocol = read_json(e4 / 'experiment.json')
    if (protocol['alpha'],protocol['beta'],protocol['seed'],protocol['shots_per_class']) != (1,5.5,42,16):
        raise ValueError('E4 protocol differs from the prescribed experiment.')
    manifest = read_json(e4 / 'cache_manifest.json')
    train = read_json(e0 / 'manifest.json')['train']
    rng, indices = np.random.default_rng(42), []
    for y in (0,1):
        candidates = np.array([i for i, r in enumerate(train) if r['label'] == y])
        indices.extend(rng.choice(candidates,16,replace=False).tolist())
    expected = [{'train_manifest_index': i, **train[i]} for i in indices]
    if manifest['selected_samples'] != expected:
        raise ValueError('Selected cache is not the fixed training-only 16-shot sample.')
    for name, field in [('cache_keys.npy','keys_sha256'),('cache_labels.npy','labels_sha256')]:
        if sha(e4 / name) != manifest[field]:
            raise ValueError('Cache array checksum mismatch.')
    keys = np.load(e4 / 'cache_keys.npy',allow_pickle=False)
    labels = np.load(e4 / 'cache_labels.npy',allow_pickle=False)
    if (keys.shape != (32,768) or not np.isfinite(keys).all()
            or not np.allclose(np.linalg.norm(keys,axis=1),1,atol=1e-6)
            or labels.tolist() != [0]*16+[1]*16):
        raise ValueError('Invalid cache keys or class labels.')
    # Independently verify the additive formula and all sidecar prediction alignment.
    with (e0 / 'predictions.csv').open(newline='',encoding='utf-8') as stream:
        reference = {(r['source'],r['image_path']):r for r in csv.DictReader(stream)}
    with (e4 / 'predictions.csv').open(newline='',encoding='utf-8') as stream:
        predictions = list(csv.DictReader(stream))
    with (e4 / 'branch_scores.csv').open(newline='',encoding='utf-8') as stream:
        branches = list(csv.DictReader(stream))
    if len(predictions) != len(branches):
        raise ValueError('Branch sidecar is incomplete.')
    diagnostic = {s: {'y':[],'p_original':[],'p_cache':[],'p_final':[]} for s in SOURCES}
    for p, r in zip(predictions,branches):
        if (p['source'],p['image_path'],p['true_label']) != (r['source'],r['image_path'],r['true_label']):
            raise ValueError('Branch sidecar row identity mismatch.')
        z,u0,u1 = (float(r[k]) for k in ('z_original','u_real','u_ai'))
        if not np.isfinite([z,u0,u1]).all() or not (0 <= u0 <= 16.00001 and 0 <= u1 <= 16.00001):
            raise ValueError('Invalid unnormalized cache support.')
        close(r['z_final'],z+u1-u0,'additive final logit')
        sigmoid = lambda t: float(np.exp(-np.logaddexp(0,-t)))
        close(r['p_final'],sigmoid(z+u1-u0),'final sigmoid')
        close(r['p_cache'],sigmoid(u1-u0),'cache softmax')
        if not np.isclose(float(r['p_original']),sigmoid(z),atol=1e-6,rtol=1e-5):
            raise ValueError('Original sigmoid is inconsistent.')
        if not np.isclose(float(r['p_original']),float(reference[p['source'],p['image_path']]['p_ai']),atol=1e-6,rtol=1e-5):
            raise ValueError('Original branch does not match E0.')
        close(p['p_ai'],r['p_final'],'primary prediction')
        group = diagnostic[p['source']]
        group['y'].append(int(p['true_label']))
        for k in ('p_original','p_cache','p_final'):group[k].append(float(r[k]))
    with (e4 / 'branch_metrics_by_source.csv').open(newline='',encoding='utf-8') as stream:
        recorded = list(csv.DictReader(stream))
    with (e4 / 'legacy_threshold_metrics_by_source.csv').open(newline='',encoding='utf-8') as stream:
        legacy = list(csv.DictReader(stream))
    if len(recorded) != 16 or len(legacy) != 8:
        raise ValueError('Incomplete branch or legacy-threshold metrics.')
    for source, group in diagnostic.items():
        y = np.array(group['y'],np.float32)
        for branch,column in [('original_head','p_original'),('cache_only','p_cache'),('legacy','p_final')]:
            t = protocol['legacy_threshold'] if branch == 'legacy' else .5
            calculated = metrics(y,np.array(group[column]),t)
            matches = [r for r in (legacy if branch == 'legacy' else recorded)
                       if r['source'] == source and (branch == 'legacy' or r['branch'] == branch)]
            if len(matches) != 1:raise ValueError('Missing or duplicated diagnostic metric row.')
            close(matches[0]['threshold'],t,'diagnostic threshold')
            for k,v in calculated.items():
                if k != 'notes':close(matches[0][k],v,k)
    out.mkdir(parents=True)
    write_csv(out / 'comparison_by_source.csv',original+fused)
    deltas = []
    for a,b in zip(sorted(fused,key=lambda r:(r['source'],r['threshold_type'])),
                   sorted(original,key=lambda r:(r['source'],r['threshold_type']))):
        deltas.append({'source':a['source'],'threshold_type':a['threshold_type'],
                       **{k+'_delta':a[k]-b[k] for k in ('accuracy','precision','recall','f1','auroc','ap','false_positive_rate')}})
    write_csv(out / 'paired_deltas.csv',deltas)
    summary = []
    for method,records in [('E0',original),('E4',fused)]:
        for mode in ('default','calibrated'):
            for name,sources in [('avg8',SOURCES),('unseen7',[s for s in SOURCES if s!='SD_v1.4']),
                                 ('sd14',['SD_v1.4']),('target3',['ADM','VQDM','BigGAN'])]:
                group=[r for r in records if r['source'] in sources and r['threshold_type']==mode]
                summary.append({'experiment':method,'seed':42,'threshold_type':mode,'group':name,
                                 **{k:float(np.mean([r[k] for r in group])) for k in ('accuracy','auroc','ap','false_positive_rate')}})
    write_csv(out / 'comparison_summary.csv',summary)
    plt=pyplot()
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,key in zip(axes,('accuracy','auroc')):
        for j,(name,records) in enumerate([('E0',original),('E4',fused)]):
            values=[next(r[key] for r in records if r['source']==s and r['threshold_type']=='default') for s in SOURCES]
            ax.bar(np.arange(8)+(j-.5)*.35,values,.35,label=name)
        ax.set(xticks=np.arange(8),xticklabels=SOURCES,ylim=(0,1.05),ylabel=key.upper())
        ax.grid(axis='y',alpha=.2)
    axes[0].legend();fig.suptitle('E0 versus E4: fixed seed 42, threshold 0.5; no training or cross-seed SD')
    fig.tight_layout();fig.savefig(out/'comparison_default.png',dpi=150);plt.close(fig)
    lines=['# E0 / E4 comparison','','alpha=1; beta=5.5; 16 training examples per class; seed=42.',
           'The original classifier is unchanged. No probability averaging or class-support normalization is used.',
           'Calibrated rows use each method\'s own independent-calibration threshold.',
           'Legacy-threshold transfer and branch metrics were independently recomputed.',
           'No repeated training seeds or cross-seed standard deviation are claimed.',
           'Previously inspected test results make this an exploratory follow-up.','','| Method | Threshold | Group | Accuracy | AUROC | AP |',
           '|---|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["experiment"]} | {r["threshold_type"]} | {r["group"]} | {r["accuracy"]:.4f} | {r["auroc"]:.4f} | {r["ap"]:.4f} |')
    (out/'comparison_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(out/'comparison_identity.json',{'test_identity_sha256':fingerprint,'e0':str(e0.resolve()),
              'e4':str(e4.resolve()),'models_locked_sha256':sha(e4/'models_locked.json')})
    print(f'Verified E0/E4 outputs, additive formula and diagnostics: {out}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e0',required=True);parser.add_argument('--e4',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();compare(args.e0,args.e4,args.output)


if __name__=='__main__':main()
