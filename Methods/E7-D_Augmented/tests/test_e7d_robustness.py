import hashlib,json,unittest
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import test_online_training as fixtures
from integration.e7d_robustness import make_inputs,evaluate_chunk,save_chunk,load_chunk,CONDITIONS
from integration.online_training import e0_tensor

class Toy(torch.nn.Module):
    def forward(self,patches,features):return features.mean(1)

class RobustnessTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.OnlineTests();self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.rows=self.f.manifest['train']
        for r in self.rows:
            with Image.open(self.f.root/Path(r['path']).relative_to('/original')) as im:
                rgb=im.convert('RGB');r['pixel_sha256']=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        self.selector=lambda x:(np.repeat(x[:32,:32].transpose(2,0,1)[None],4,axis=0),np.zeros((4,2),np.int32))
    def test_all_four_conditions_share_pixels_and_preserve_identity(self):
        import io
        for name,c in CONDITIONS.items():
            r=self.rows[0];raw=(self.f.root/Path(r['path']).relative_to('/original')).read_bytes()
            captured=[]
            def selector(pixels):captured.append(pixels.copy());return self.selector(pixels)
            tensor,patches,audit=make_inputs(raw,r,c,selector)
            with Image.fromarray(captured[0]) as image:torch.testing.assert_close(tensor,e0_tensor(image),rtol=0,atol=0)
            self.assertEqual(audit['assigned_condition'],name);self.assertEqual(audit['executed_condition'],name)
    def test_small_resolution_has_explicit_fallback(self):
        import io
        im=Image.new('RGB',(80,120));b=io.BytesIO();im.save(b,format='PNG');raw=b.getvalue()
        r=dict(self.rows[0],sha256=hashlib.sha256(raw).hexdigest(),pixel_sha256=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
        _,_,audit=make_inputs(raw,r,CONDITIONS['resolution'],self.selector)
        self.assertEqual(audit['executed_condition'],'clean');self.assertTrue(audit['fallback_reason'])
    def test_predictions_and_corruption_failure_retained(self):
        (self.f.root/Path(self.rows[1]['path']).relative_to('/original')).write_bytes(b'broken')
        encoder=fixtures.MockEncoder().eval().requires_grad_(False);head=torch.nn.Linear(768,1).eval().requires_grad_(False)
        result=evaluate_chunk(self.rows,'SD_v1.4','jpeg',self.f.root,Path('/original'),self.selector,encoder,Toy(),head,torch.device('cpu'),2)
        self.assertEqual(len(result),4);self.assertEqual(result[1]['status'],'failed');self.assertIsNone(result[1]['score_e7d'])
        self.assertEqual([r['label'] for r in result],[r['label'] for r in self.rows])
        self.assertTrue(all(0<=r['score_e7d']<=1 and 0<=r['score_e0_aug']<=1 for r in result if r['status']=='ok'))
    def test_resume_validates_chunk_hash_and_manifest_identity(self):
        from integration.local_validation import identity
        p=self.f.root/'chunk.json';save_chunk(p,dict(signature='sig',rows_sha256=identity(self.rows),predictions=[dict(label=r['label']) for r in self.rows]))
        self.assertEqual(len(load_chunk(p,'sig',self.rows)),4)
        with self.assertRaises(ValueError):load_chunk(p,'sig',self.rows[::-1])
        p.write_text('{}')
        with self.assertRaises(ValueError):load_chunk(p,'sig',self.rows)

if __name__=='__main__':unittest.main()
