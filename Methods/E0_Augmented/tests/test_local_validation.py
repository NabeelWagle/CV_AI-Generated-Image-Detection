import hashlib
import json
from pathlib import Path
import tempfile
import unittest
try:
    import numpy as np
    from integration.local_validation import select_balanced, Reference, identity
    from integration.clip_parity import compare_features, verified_rgb
except ImportError as exc:
    raise unittest.SkipTest(str(exc))


class ValidationTests(unittest.TestCase):
    def rows(self):
        return [dict(path=f'/old/sd/train/{"ai" if i%2 else "nature"}/{i}.png',label=i%2,
                     pixel_sha256=str(i),sha256=str(i)) for i in range(20)]

    def test_sampling_is_order_independent_balanced_and_excludes_content(self):
        rows=self.rows()
        a=select_balanced(rows,3,42,'train',Path('/old'),{'0','1'})
        b=select_balanced(rows[::-1],3,42,'train',Path('/old'),{'0','1'})
        self.assertEqual([r['relative_path'] for r in a],[r['relative_path'] for r in b])
        self.assertEqual([r['label'] for r in a],[0,0,0,1,1,1])
        self.assertFalse({'0','1'}&{r['pixel_sha256'] for r in a})
        for r in a:self.assertEqual(rows[r['cache_row']]['path'],r['original_path'])

    def test_insufficient_unique_content_fails(self):
        rows=self.rows()
        for r in rows:r['pixel_sha256']='same'
        with self.assertRaises(ValueError):select_balanced(rows,2,42,'train',Path('/old'),set())

    def test_unsafe_or_mislabeled_paths_fail(self):
        rows=self.rows();rows[0]['path']='/old/../sd/train/nature/0.png'
        with self.assertRaises(ValueError):select_balanced(rows,10,42,'train',Path('/old'),set())

    def test_feature_gate_detects_error_and_degenerate_vectors(self):
        x=np.ones(768,dtype=np.float32)
        self.assertTrue(compare_features(x,x)['passed'])
        self.assertFalse(compare_features(x,x*1.1)['passed'])
        with self.assertRaises(ValueError):compare_features(x,np.zeros(768))
        with self.assertRaises(ValueError):compare_features(x,np.full(768,np.nan))

    def test_real_image_identity_verifier(self):
        import io
        from PIL import Image
        im=Image.new('RGB',(30,20),'red');buf=io.BytesIO();im.save(buf,format='PNG');raw=buf.getvalue()
        r=dict(sha256=hashlib.sha256(raw).hexdigest(),pixel_sha256=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
        with verified_rgb(raw,r) as actual:self.assertEqual(actual.size,(30,20))
        with self.assertRaises(ValueError):verified_rgb(raw+b'changed',r)

    def test_cache_rows_binding_and_tamper_detection(self):
        # Minimal reference object exercising the production row/chunk validator.
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);d=base/'features/train';d.mkdir(parents=True)
            rows=self.rows()[:2];values=np.ones((2,768),np.float32);np.save(d/'part.npy',values)
            binding=dict(manifest_sha256='manifest',clip_sha256='clip')
            index=dict(n=2,rows_sha256=identity(rows),binding=identity({'rows':rows,'context':'manifestclip'}),
                       chunks=[dict(file='part.npy',start=0,end=2,sha256=hashlib.sha256((d/'part.npy').read_bytes()).hexdigest())])
            (d/'index.json').write_text(json.dumps(index))
            ref=Reference.__new__(Reference);ref.root=base;ref.binding=binding;ref.dev={'train':rows};ref.verified=set()
            np.testing.assert_array_equal(ref.features('train',[1,0]),values)
            (d/'part.npy').write_bytes(b'broken');ref.verified.clear()
            with self.assertRaisesRegex(ValueError,'hash mismatch'):ref.features('train',[0])

if __name__=='__main__':unittest.main()
