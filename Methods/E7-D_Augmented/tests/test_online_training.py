import hashlib
from pathlib import Path
import tempfile
import unittest

from PIL import Image
try:
    import numpy as np
    import torch
    from integration.online_training import MemoizedTrainingFeatures, OnlineTrainingFeatures, TrainingPolicy, e0_tensor
    from integration.team_runtime import team_modules
except ImportError as exc:
    raise unittest.SkipTest(f'Optional online-training dependencies unavailable: {exc}')


class MockEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.calls = 0

    def encode_image(self, x):
        self.calls += 1
        return x.mean((2, 3)).repeat(1, 256) * self.scale


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rows = []
        for i, label in enumerate([0, 1, 0, 1]):
            relative = Path('sd/train') / ('ai' if label else 'nature') / f'{i}.png'
            p = self.root / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(i)
            Image.fromarray(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)).save(p)
            rows.append({'path': '/original/' + relative.as_posix(), 'label': label,
                         'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'pixel_sha256': str(i)})
        self.manifest = {'train': rows, 'validation': [], 'calibration': []}
        self.encoder = MockEncoder()

    def features(self, name='clean'):
        return OnlineTrainingFeatures(self.manifest, '/original', self.root, self.encoder,
               TrainingPolicy([{'probability': 1, 'corruption': {'name': name}}]), encode_batch_size=2)

    def test_clean_preprocessing_matches_e0_formula(self):
        f = self.features()
        p = self.root / f.ids[0]
        with Image.open(p) as im:
            expected = np.asarray(im.convert('RGB').resize((224,224), Image.Resampling.BICUBIC), np.float32)/255
        expected = (expected - np.array([.48145466,.4578275,.40821073],np.float32))/np.array([.26862954,.26130258,.27577711],np.float32)
        np.testing.assert_array_equal(f.tensor(0).numpy(), expected.transpose(2,0,1))

    def test_order_labels_frozen_encoder_and_no_outputs(self):
        f = self.features('jpeg')
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        a, b = f[[3,0]], f[[0,3]]
        np.testing.assert_array_equal(a, b[::-1])
        self.assertEqual([r['label'] for r in f.rows], [0,1,0,1])
        self.assertFalse(self.encoder.scale.requires_grad)
        self.assertIsNone(self.encoder.scale.grad)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_no_feature_cache_and_slice_support(self):
        f = self.features('blur')
        np.testing.assert_array_equal(f[:], f[:])
        self.assertEqual(self.encoder.calls, 4)
        self.assertEqual(f[:0].shape, (0,768))
        self.assertEqual(f[0].shape, (768,))

    def test_head_can_train_without_updating_encoder(self):
        f = self.features('resolution')
        head = torch.nn.Linear(768,1)
        initial = head.weight.detach().clone()
        optimizer = torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=0)
        x = torch.from_numpy(f[np.array([2,0,3,1])])
        y = torch.tensor([0.,0.,1.,1.])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(x).flatten(),y)
        loss.backward(); optimizer.step()
        self.assertFalse(torch.equal(initial,head.weight))
        self.assertIsNone(self.encoder.scale.grad)

    def test_changed_image_rejected(self):
        f = self.features()
        (self.root/f.ids[0]).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'hash mismatch'): f[0]

    def test_split_overlap_rejected(self):
        self.manifest['validation'] = [self.manifest['train'][0]]
        with self.assertRaisesRegex(ValueError,'overlap'): self.features()

    def test_label_mismatch_rejected(self):
        self.manifest['train'][0]['label'] = 1
        with self.assertRaisesRegex(ValueError,'label mismatch'): self.features()

    def test_escape_rejected(self):
        self.manifest['train'][0]['path'] = '/original/../sd/train/nature/0.png'
        with self.assertRaises(ValueError): self.features()

    def test_small_resolution_fails_explicitly(self):
        f = self.features('resolution')
        p = self.root/f.ids[0]
        Image.new('RGB',(80,120)).save(p)
        f.rows[0]['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,'Training image'): f[0]

    def test_memoized_features_exact_and_does_not_reencode(self):
        source = self.features('jpeg')
        expected_first = source[[3, 0]]
        calls = source.encoder.calls
        cached = MemoizedTrainingFeatures(source)
        first = cached[[3, 0]]
        np.testing.assert_array_equal(first, expected_first)
        self.assertEqual(source.encoder.calls, calls + 1)
        second = cached[[0, 3]]
        np.testing.assert_array_equal(second, expected_first[::-1])
        self.assertEqual(source.encoder.calls, calls + 1)
        scalar = cached[1]
        self.assertEqual(scalar.shape, (768,))
        expected_all = source[:]
        before = source.encoder.calls
        np.testing.assert_array_equal(cached[:], expected_all)
        self.assertEqual(source.encoder.calls, before + 1)
        self.assertEqual(cached.dtype, np.dtype('float32'))
        self.assertEqual(cached.shape, (4, 768))

    @unittest.skipUnless(Path("full_20261104_220415/code_snapshot").is_dir(), "Optional private E0 trainer snapshot is not distributed")
    def test_original_train_arrays_accepts_memoized_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            source = self.features('jpeg')
            cached = MemoizedTrainingFeatures(source)
            validation = self.features('clean')
            val_x = validation[:]
            val_y = np.array([0, 1, 0, 1], np.float32)
            train_y = np.array([0, 1, 0, 1], np.float32)
            config = dict(seed=42, cpu_threads=1, head_batch_size=2, max_epochs=2,
                          patience=5, min_delta=1e-4, feature_dim=768, threshold=.5)
            root = Path('full_20261104_220415/code_snapshot').resolve()
            with team_modules(root, ['training']) as modules:
                modules['training'].train_arrays(config, output, cached, train_y,
                                                 val_x, val_y, {'contract': 'memoized'})
            self.assertTrue((output / 'best.pth').is_file())
            self.assertTrue((output / 'training_history.csv').is_file())
            # Without the cache the two epochs and two metrics passes would need 8
            # source batches; memoization keeps the count below that bound.
            self.assertLess(source.encoder.calls, 8)

    def test_policy_validation_and_repeatability(self):
        with self.assertRaises(ValueError): TrainingPolicy([])
        with self.assertRaises(ValueError): TrainingPolicy([{'probability':.5,'corruption':{'name':'clean'}}])
        choices = [{'probability':.25,'corruption':{'name':n}} for n in ['clean','jpeg','blur','resolution']]
        a,b = TrainingPolicy(choices),TrainingPolicy(choices)
        self.assertEqual([a.select(str(i)).name for i in range(100)], [b.select(str(i)).name for i in range(100)])


if __name__ == '__main__':
    unittest.main()
