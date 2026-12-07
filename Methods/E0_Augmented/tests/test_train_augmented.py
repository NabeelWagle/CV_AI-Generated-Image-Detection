import json
from pathlib import Path
import tempfile
import unittest

from integration.local_validation import sha
from integration.train_augmented import preflight_complete, validate_config


class One:
    def __len__(self):
        return 1


class RunnerConfigTests(unittest.TestCase):
    def base(self):
        return {
            'model': 'E0', 'mode': 'pilot', 'seed': 42, 'pilot_epochs': 1,
            'device': 'cpu', 'encode_batch_size': 2, 'checkpoint_every_updates': 25,
            'training_feature_cache': 'memory', 'baseline': '/tmp/baseline',
            'image_root': '/tmp/images', 'ufd_root': '/tmp/ufd',
            'clip_weights': '/tmp/clip.pt', 'parity_summary': '/tmp/parity.json',
            'selection': '/tmp/selection.json', 'output': '/tmp/new-output',
            'small_image_policy': 'clean_fallback',
            'choices': [{'probability': 1, 'corruption': {'name': 'clean'}}],
        }

    def test_memory_cache_config_is_accepted(self):
        validate_config(self.base())

    def test_unknown_cache_mode_is_rejected(self):
        config = self.base()
        config['training_feature_cache'] = 'disk'
        with self.assertRaisesRegex(ValueError, 'training_feature_cache'):
            validate_config(config)

    def test_preflight_complete_requires_matching_csv_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            audit = out / 'input_audit.csv'
            audit.write_text('a,b\n1,2\n')
            (out / 'preflight.json').write_text(json.dumps({
                'status': 'passed', 'train': 1, 'validation': 1,
                'input_audit_sha256': sha(audit)}))
            self.assertTrue(preflight_complete(out, One(), One()))
            audit.write_text('a,b\n1,3\n')
            self.assertFalse(preflight_complete(out, One(), One()))
            (out / 'preflight.json').write_text(json.dumps({'status': 'failed', 'train': 1, 'validation': 1}))
            self.assertFalse(preflight_complete(out, One(), One()))


if __name__ == '__main__':
    unittest.main()
