"""Synthetic-only checks of E4 mathematics, data boundaries, recovery and output compatibility."""
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT, SOURCES, identity, read_json, save_json, sha
from data import inspect_cache, manifests, validate_reference
from engine import (build_cache, load_head, load_keys, normalize, score_block, score_split,
                    selected_indices)
from metrics import metrics, select_threshold
from reporting import prediction_row, write_csv
from run_experiment import (assert_original, calibrate, evaluate, prepare, read_references,
                            summary_for, validate_run, verify_lock)
from compare_e4 import compare
from export_results import export_results

torch.set_num_threads(1)


def fixture(root, calibration_n=12):
    b,images=root/'baseline',root/'images'
    b.mkdir();images.mkdir()
    groups={}
    for split,n in [('train',64),('validation',12),('calibration',calibration_n)]:
        groups[split]=[{'path':f'/original/Datasets/{split}/{i}.png','label':i%2,
                       'sha256':identity([split,i]),'pixel_sha256':identity(['pixels',split,i])} for i in range(n)]
    for number,source in enumerate(SOURCES):
        rows=[]
        for y in (0,1):
            for i in range(3):
                relative=Path(source)/f'{y}_{i}.png'
                path=images/relative;path.parent.mkdir(exist_ok=True)
                Image.new('RGB',(43+i,31),(number*20+i,y*100+30,70+i)).save(path)
                rows.append({'path':'/original/Datasets/'+relative.as_posix(),'label':y,
                             'sha256':sha(path),'pixel_sha256':identity([source,y,i])})
        groups['test_'+source]=rows
    dev={s:groups[s] for s in ('train','validation','calibration')}
    save_json(b/'manifest.json',{**dev,'test_paths':{s:groups['test_'+s] for s in SOURCES}})
    binding={'manifest_sha256':sha(b/'manifest.json'),'clip_sha256':'a'*64}
    save_json(b/'identity.json',binding)
    save_json(b/'config.json',{'data_root':'/original/Datasets'})
    save_json(b/'test_manifest.json',{'rows':{s:groups['test_'+s] for s in SOURCES}})
    save_json(b/'example_manifest.json',{s:groups['test_'+s] for s in SOURCES})
    save_json(b/'counts.json',{s:{'total':len(g)} for s,g in dev.items()})
    rng=np.random.default_rng(17)
    for split,rows in groups.items():
        d=b/'features'/split;d.mkdir(parents=True)
        y=np.array([r['label'] for r in rows])
        x=rng.normal(0,.15,(len(rows),768)).astype(np.float32)
        x[:,0]+=(2*y-1)*.5
        np.save(d/'part.npy',x)
        token=identity({'rows':rows,'context':binding['manifest_sha256']+binding['clip_sha256']})
        save_json(d/'index.json',{'n':len(rows),'rows_sha256':identity(rows),'binding':token,
                  'chunks':[{'file':'part.npy','start':0,'end':len(rows),'sha256':sha(d/'part.npy')}]})
    head=torch.nn.Linear(768,1)
    with torch.no_grad():head.weight.zero_();head.weight[0,0]=2;head.bias.fill_(-.1)
    torch.save(head.state_dict(),b/'best.pth')
    threshold=.42988142371177673
    save_json(b/'threshold.json',{'threshold':threshold,'checkpoint_sha256':sha(b/'best.pth')})
    save_json(b/'training_complete.json',{'checkpoint_sha256':sha(b/'best.pth')})
    def p_for(split):
        x=np.load(b/'features'/split/'part.npy')
        with torch.no_grad():return head(torch.from_numpy(x)).flatten().sigmoid().numpy()
    p=p_for('calibration')
    write_csv(b/'calibration_predictions.csv',({'image_path':r['path'],'true_label':r['label'],'p_ai':float(v)}
                                            for r,v in zip(groups['calibration'],p)))
    predictions=[];table=[]
    for source in SOURCES:
        rows=groups['test_'+source];p=p_for('test_'+source)
        predictions.extend(prediction_row(source,r,v,threshold) for r,v in zip(rows,p))
        y=np.array([r['label'] for r in rows],np.float32)
        for mode,t in [('default',.5),('calibrated',threshold)]:
            table.append({'source':source,'threshold_type':mode,'threshold':t,**metrics(y,p,t)})
    write_csv(b/'predictions.csv',predictions);write_csv(b/'metrics_by_source.csv',table)
    save_json(b/'summary.json',summary_for(table,('default','calibrated')))
    save_json(b/'completed.json',{'status':'passed','test_images':48,'predictions_sha256':sha(b/'predictions.csv')})
    names=['config.json','identity.json','manifest.json','test_manifest.json','example_manifest.json','counts.json',
           'best.pth','threshold.json','training_complete.json','calibration_predictions.csv','predictions.csv',
           'metrics_by_source.csv','summary.json','completed.json']
    names += [str(p.relative_to(b)) for p in sorted((b/'features').glob('*/index.json'))]
    expected={'files':{name:sha(b/name) for name in names}}
    c={'baseline_dir':str(b),'image_root':str(images),'output_dir':str(root/'results'),'device':'cpu','cpu_threads':1}
    return c,expected,groups


class E4Tests(unittest.TestCase):
    def test_standalone_cli_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);c,expected,_=fixture(root)
            package=root/'standalone';package.mkdir()
            for p in ROOT.iterdir():
                if p.is_file():shutil.copy2(p,package/p.name)
            save_json(package/'expected_baseline.json',expected)
            save_json(package/'config.json',c)
            command=[sys.executable,str(package/'run_experiment.py')]
            for stage in ('check','all','all'):
                run=subprocess.run(command+[stage,'--config',str(package/'config.json')],
                                   cwd=package,capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
            self.assertIn('Skipping verified completed E4 evaluation.',run.stdout)
            changed={**c,'cpu_threads':2};save_json(package/'config.json',changed)
            run=subprocess.run(command+['all','--config',str(package/'config.json')],
                               cwd=package,capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('changed since prepare',run.stderr)

    def test_logit_equivalence_and_literal_support_sum(self):
        z=torch.tensor([-1000.,-1.1,0.,2.,1000.],dtype=torch.float64)
        torch.testing.assert_close(torch.stack([torch.zeros_like(z),z],dim=1).softmax(1)[:,1],z.sigmoid())
        raw=np.zeros((2,768),np.float32);raw[0,0]=2;raw[1,1]=3
        keys=np.zeros((32,768),np.float32);keys[:16,0]=1;keys[16:,1]=1
        labels=torch.tensor([0]*16+[1]*16)
        head=torch.nn.Linear(768,1).requires_grad_(False)
        with torch.no_grad():head.weight.zero_();head.weight[0,0]=2;head.bias.fill_(-.1)
        state={k:v.clone() for k,v in head.state_dict().items()}
        actual=score_block(head,raw,torch.from_numpy(keys),labels)
        np.testing.assert_allclose(actual[:,0],[3.9,-.1],atol=1e-6) # Raw features, not normalized head input.
        expected=np.array([[16,16*np.exp(-5.5)],[16*np.exp(-5.5),16]])
        np.testing.assert_allclose(actual[:,2:4],expected,rtol=1e-6)
        np.testing.assert_allclose(actual[:,4],actual[:,0]+expected[:,1]-expected[:,0],atol=1e-6)
        final=torch.from_numpy(np.column_stack([actual[:,2],actual[:,0]+actual[:,3]])).softmax(1)[:,1].numpy()
        np.testing.assert_allclose(actual[:,6],final,rtol=1e-12)
        for k,v in head.state_dict().items():self.assertTrue(torch.equal(v,state[k]))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in head.parameters()))

    def test_invalid_features_and_fixed_sampling(self):
        rows=[{'label':i%2,'path':str(i)} for i in range(80)]
        a=selected_indices(rows)
        np.random.seed(991)
        self.assertEqual(a,selected_indices(rows));self.assertEqual(len(set(a)),32)
        self.assertEqual([rows[i]['label'] for i in a],[0]*16+[1]*16)
        rng=np.random.default_rng(42)
        expected=rng.choice(np.arange(0,80,2),16,replace=False).tolist()+rng.choice(np.arange(1,80,2),16,replace=False).tolist()
        self.assertEqual(a,expected)
        for a in [np.zeros((1,768),np.float32),np.full((1,768),np.nan,np.float32)]:
            with self.assertRaises(ValueError):normalize(a)
        with self.assertRaises(ValueError):selected_indices(rows[:20])

    def test_resume_matches_full_and_corruption_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            c,e,groups=fixture(Path(temp),calibration_n=1030)
            p=read_json(ROOT/'experiment.json');prepare(c,p,e)
            out=Path(c['output_dir']);head=load_head(c['baseline_dir']);keys,labels=load_keys(out,'cpu')
            with self.assertRaises(InterruptedError):
                score_split(c,out,'calibration',groups['calibration'],head,keys,labels,stop_after=1)
            index=out/'score_chunks/calibration/index.json'
            self.assertEqual(len(read_json(index)['chunks']),1)
            resumed=score_split(c,out,'calibration',groups['calibration'],head,keys,labels)
            raw=np.load(Path(c['baseline_dir'])/'features/calibration/part.npy')
            reference=np.concatenate([score_block(head,raw[i:i+1024],keys,labels) for i in range(0,len(raw),1024)])
            np.testing.assert_array_equal(resumed,reference)
            part=index.parent/read_json(index)['chunks'][0]['file']
            with part.open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):score_split(c,out,'calibration',groups['calibration'],head,keys,labels)

    def test_calibration_boundary_identity_and_ties(self):
        y=np.array([0,0,1,1],np.float32);p=np.array([.1,.2,.8,.9])
        self.assertEqual(select_threshold(y,p),.5)
        with tempfile.TemporaryDirectory() as temp:
            c,e,groups=fixture(Path(temp));protocol=read_json(ROOT/'experiment.json')
            prepare(c,protocol,e);out=Path(c['output_dir'])
            validate_run(c,protocol,e)
            cache=read_json(out/'cache_manifest.json')
            self.assertEqual(cache['source_split'],'train')
            self.assertTrue(all(r['path'] in {v['path'] for v in groups['train']} for r in cache['selected_samples']))
            with self.assertRaises(FileNotFoundError):verify_lock(out)
            before=sha(Path(c['baseline_dir'])/'best.pth')
            calibrate(c,protocol,out)
            self.assertEqual(before,sha(Path(c['baseline_dir'])/'best.pth'))
            self.assertFalse((out/'score_chunks/test_ADM').exists())
            verify_lock(out)
            keys=out/'cache_keys.npy'
            with keys.open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):verify_lock(out)
            with self.assertRaises(ValueError):validate_run(c,protocol,e)

    def test_full_outputs_export_and_comparison(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);c,e,groups=fixture(root)
            p=read_json(ROOT/'experiment.json');prepare(c,p,e);out=Path(c['output_dir'])
            calibrate(c,p,out);evaluate(c,p,out)
            done=read_json(out/'completed.json')
            self.assertEqual(done['test_images'],48);self.assertFalse(done['training_performed'])
            self.assertEqual(len(list((out/'plots').glob('*.png'))),16)
            self.assertEqual(len(list((out/'panels').glob('*.png'))),8)
            for name in ('best.pth','last.pth','training_history.csv','training_curves.png'):
                self.assertFalse((out/name).exists())
            with (out/'predictions.csv').open() as stream:
                reader=csv.DictReader(stream)
                self.assertEqual(reader.fieldnames,['source','image_path','true_label','true_class','p_ai','p_real',
                    'default_threshold','default_prediction','default_confidence','default_correct',
                    'calibrated_threshold','calibrated_prediction','calibrated_confidence','calibrated_correct'])
                self.assertEqual(len(list(reader)),48)
            with (out/'metrics_by_source.csv').open() as stream:
                reader=csv.DictReader(stream)
                self.assertEqual(reader.fieldnames,['source','threshold_type','threshold','n','n_real','n_fake',
                    'correct','accuracy','precision','recall','f1','auroc','ap','TP','TN','FP','FN','notes'])
                self.assertEqual(len(list(reader)),16)
            evaluate(c,p,out) # Completed results are verified and skipped without new inference.
            compare(c['baseline_dir'],out,root/'comparison')
            export_results(out,root/'E4_results.tar.gz')
            import tarfile
            extracted=root/'extracted';extracted.mkdir()
            with tarfile.open(root/'E4_results.tar.gz') as tar:
                self.assertFalse(any('/score_chunks/' in n or n.endswith('/manifest.json') for n in tar.getnames()))
                tar.extractall(extracted) # Archive was generated locally from this synthetic fixture.
            compare(c['baseline_dir'],extracted/out.name,root/'exported_comparison')
            if os.getenv('E4_PREVIEW_DIR'):
                target=Path(os.environ['E4_PREVIEW_DIR']);target.mkdir(parents=True,exist_ok=True)
                shutil.copy2(out/'panels/ADM.png',target/'synthetic_ADM_panel.png')
                shutil.copy2(root/'comparison/comparison_default.png',target/'synthetic_comparison.png')
            path=out/'branch_scores.csv'
            with path.open() as stream:rows=list(csv.DictReader(stream))
            rows[0]['z_final']=str(float(rows[0]['z_final'])+1)
            write_csv(path,rows)
            with self.assertRaises(ValueError):compare(c['baseline_dir'],out,root/'bad_comparison')


if __name__=='__main__':unittest.main(verbosity=2)
