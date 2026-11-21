import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image

import test_online_training as fixtures
from integration.e7d_pairs import paired_input,build_split,validate_groups
from integration.online_training import TrainingPolicy,e0_tensor
from integration.team_runtime import team_modules


class PairTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.OnlineTests();self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.root=self.fixture.root;self.rows=self.fixture.manifest['train'];self.encoder=fixtures.MockEncoder().requires_grad_(False).eval()
        for row in self.rows:
            path=self.root/Path(row['path']).relative_to('/original')
            with Image.open(path) as im:
                rgb=im.convert('RGB');row['pixel_sha256']=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()

    def test_all_conditions_same_pixels_and_clean_holdout(self):
        r=self.rows[0];raw=(self.root/Path(r['path']).relative_to('/original')).read_bytes()
        for name in ('clean','jpeg','resolution','blur'):
            captured=[]
            def selector(pixels):
                captured.append(pixels.copy())
                return np.repeat(pixels[:32,:32].transpose(2,0,1)[None],4,axis=0),np.zeros((4,2),np.int32)
            policy=TrainingPolicy([dict(probability=1,corruption=dict(name=name))],42,'clean_fallback')
            t,p,a=paired_input(raw,r,'train','/original',policy,selector)
            with Image.fromarray(captured[-1]) as im:torch.testing.assert_close(t,e0_tensor(im),rtol=0,atol=0)
            self.assertEqual(a['executed_condition'],name);self.assertEqual(a['label'],r['label'])
            _,_,holdout=paired_input(raw,r,'validation','/original',policy,selector)
            self.assertEqual(holdout['executed_condition'],'clean')

    def test_small_image_fallback(self):
        import io
        im=Image.new('RGB',(140,87),'red');b=io.BytesIO();im.save(b,format='PNG');raw=b.getvalue()
        row=dict(self.rows[0],sha256=hashlib.sha256(raw).hexdigest(),pixel_sha256=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
        selector=lambda pixels:(np.zeros((4,3,32,32),np.uint8),np.zeros((4,2),np.int32))
        policy=TrainingPolicy([dict(probability=1,corruption=dict(name='resolution'))],42,'clean_fallback')
        _,_,audit=paired_input(raw,row,'train','/original',policy,selector)
        self.assertEqual(audit['assigned_condition'],'resolution');self.assertEqual(audit['executed_condition'],'clean')
        self.assertTrue(audit['fallback_reason']);self.assertEqual(audit['height'],87)

    def test_resume_no_reencode_committed_chunks_and_tamper(self):
        policy=TrainingPolicy([dict(probability=1,corruption=dict(name='jpeg'))])
        selector=lambda pixels:(np.repeat(pixels[:32,:32].transpose(2,0,1)[None],4,axis=0),np.zeros((4,2),np.int32))
        out=self.root/'cache';args=(out,self.rows,'train',self.root,'/original',policy,selector,self.encoder,'cpu')
        encode=self.encoder.encode_image;calls=[0]
        def interrupted(x):
            calls[0]+=1
            if calls[0]==2:raise RuntimeError('simulated interruption')
            return encode(x)
        with patch.object(self.encoder,'encode_image',side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError,'simulated'):build_split(*args,chunk_size=2)
        self.assertEqual(len(json.loads((out/'index.json').read_text())['chunks']),1)
        before=self.encoder.calls
        build_split(*args,chunk_size=2,resume=True)
        self.assertEqual(self.encoder.calls,before+1)
        before=self.encoder.calls;build_split(*args,chunk_size=2,resume=True);self.assertEqual(self.encoder.calls,before)
        arr=np.load(out/'clip.npy',mmap_mode='r+');arr[0,0]+=1;arr.flush()
        with self.assertRaisesRegex(ValueError,'modified'):build_split(*args,chunk_size=2,resume=True)

    def test_ready_file_identity_and_audit_validation(self):
        from integration.e7d_train import validate_cache
        from integration.e7d_pairs import atomic
        from integration.local_validation import sha, identity
        out=self.root/'ready_cache';out.mkdir()
        policy=TrainingPolicy([dict(probability=1,corruption=dict(name='clean'))])
        selector=lambda pixels:(np.zeros((4,3,32,32),np.uint8),np.zeros((4,2),np.int32))
        groups={'train':self.rows[:2],'validation':self.rows[2:]};files={};splits={}
        for split,rows in groups.items():
            result=build_split(out/split,rows,split,self.root,'/original',policy,selector,self.encoder,'cpu',chunk_size=2)
            splits[split]=result
            files.update({split+'/'+name:digest for name,digest in result['files'].items()})
        ctx=dict(protocol='e7d-e0-paired-v1',groups_sha256=identity(groups),e7d_source={})
        atomic(out/'context.json',ctx);atomic(out/'ready.json',dict(context=ctx,groups=groups,files=files,splits=splits))
        rec=validate_cache(out,self.root)
        self.assertEqual(len(rec['relative_paths']['train']),2)
        audit=next((out/'train').glob('audit_*.json'));audit.write_text('[]')
        with self.assertRaisesRegex(ValueError,'audit changed'):validate_cache(out,self.root)

    def test_split_leakage_rejected(self):
        with self.assertRaisesRegex(ValueError,'overlap'):validate_groups(dict(train=self.rows,validation=self.rows))
        with self.assertRaisesRegex(ValueError,'overlap'):validate_groups(dict(train=self.rows,test_SD=self.rows))

    def test_bad_original_rejected(self):
        policy=TrainingPolicy([dict(probability=1,corruption=dict(name='clean'))])
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            paired_input(b'corrupt',self.rows[0],'train','/original',policy,None)

if __name__=='__main__':unittest.main()
