import hashlib
import json
from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from integration.check_full_manifest import check, pixel_sha


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ManifestCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.original = self.root / 'original'
        self.rows = {}
        for split_index, split in enumerate(('train', 'validation', 'calibration')):
            rows = []
            for label, folder in ((0, 'nature'), (1, 'ai')):
                relative = Path('imagenet_ai_0419_sdv4/train') / folder / f'{split}_{label}.png'
                path = self.original / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new('RGB', (12, 10), (label * 80 + split_index, split_index, label)).save(path)
                rows.append({'path': str(path), 'label': label, 'sha256': digest(path),
                             'pixel_sha256': pixel_sha(path)})
            self.rows[split] = rows
        manifest = {**self.rows, 'test_paths': {}}
        (self.root / 'manifest.json').write_text(json.dumps(manifest))
        (self.root / 'test_manifest.json').write_text(json.dumps({'rows': {}}))
        (self.root / 'example_manifest.json').write_text(json.dumps({}))
        (self.root / 'config.json').write_text(json.dumps({'data_root': str(self.original)}))
        (self.root / 'identity.json').write_text(json.dumps({
            'manifest_sha256': digest(self.root / 'manifest.json')}))

    def args(self, **kwargs):
        value = dict(baseline=self.root, image_root=self.original, verify_hashes=True,
                     sample=0, limit=0, include_test=False)
        value.update(kwargs)
        return Namespace(**value)

    def test_complete_mapping_and_hashes(self):
        summary, problems = check(self.args())
        self.assertEqual(problems, [])
        self.assertEqual(summary['status'], 'passed')
        self.assertEqual(summary['splits']['train']['rows'], 2)
        self.assertEqual(summary['splits']['train']['checked'], 2)

    def test_changed_pixel_is_reported(self):
        path = self.original / 'imagenet_ai_0419_sdv4/train/nature/validation_0.png'
        Image.new('RGB', (12, 10), (1, 2, 3)).save(path)
        summary, problems = check(self.args())
        self.assertEqual(summary['status'], 'failed')
        self.assertTrue(any('pixel' in item['error'].lower() or 'sha' in item['error'].lower()
                            for item in problems))

    def test_missing_file_is_reported(self):
        (self.original / 'imagenet_ai_0419_sdv4/train/ai/train_1.png').unlink()
        summary, problems = check(self.args(verify_hashes=False))
        self.assertEqual(summary['status'], 'failed')
        self.assertTrue(any('No such file' in item['error'] for item in problems))


if __name__ == '__main__':
    unittest.main()
