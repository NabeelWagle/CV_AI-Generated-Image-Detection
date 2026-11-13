"""Portable checks, separate from augmentation's Pillow-only test suite."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from evaluation.common import REPO_ROOT, DEFAULT_CONFIG, load_settings, validate_run_name, canonical_configuration
from evaluation.metrics import metrics
from evaluation.prepare import collect_records, fetch_checked

class PortableReferenceTests(unittest.TestCase):
    def test_saved_configuration_can_resume_with_tuple_parameters(self):
        raw={'resolution':{'size':(112,112)},'threshold':0.5}
        saved=json.loads(json.dumps(raw))
        self.assertEqual(canonical_configuration(raw),saved)
        self.assertEqual(canonical_configuration(saved),saved)

    def test_config_paths_are_repo_relative_not_cwd_relative(self):
        with tempfile.TemporaryDirectory() as temporary:
            original=Path.cwd()
            try:
                os.chdir(temporary)
                with patch.dict(os.environ,{},clear=True):
                    settings=load_settings()
                self.assertEqual(settings['workspace'],REPO_ROOT)
                self.assertEqual(settings['archive'],REPO_ROOT/'data/genimage_test.zip')
            finally:
                os.chdir(original)

    def test_workspace_and_upstream_override_need_no_user_name(self):
        with tempfile.TemporaryDirectory(prefix='another-student-') as temporary:
            workspace=Path(temporary)/'my private workspace'
            upstream=Path(temporary)/'independent UFD'
            with patch.dict(os.environ,{'EVAL_WORKSPACE':str(workspace),'UFD_ROOT':str(upstream)}):
                settings=load_settings()
            self.assertEqual(settings['archive'],workspace/'data/genimage_test.zip')
            self.assertEqual(settings['ufd_root'],upstream)
            self.assertEqual(settings['output_root'],workspace/'runs')

    def test_cli_workspace_precedes_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            chosen=Path(temporary)/'chosen'
            with patch.dict(os.environ,{'EVAL_WORKSPACE':str(Path(temporary)/'other')}):
                self.assertEqual(load_settings(workspace=chosen)['workspace'],chosen)

    def test_run_path_escape_is_rejected(self):
        for name in ('../other','a/b','', '/tmp/other','a\\b'):
            with self.subTest(name=name),self.assertRaises(ValueError):
                validate_run_name(name)
        self.assertEqual(validate_run_name('reference_01'), 'reference_01')

    def test_metrics_perfect_ties_and_failed_detections(self):
        perfect=metrics([0,0,1,1],[0.1,0.2,0.8,0.9])
        self.assertTrue(all(perfect[key]==1 for key in ('accuracy','precision','recall','f1','auroc','ap')))
        ties=metrics([0,1],[0.5,0.5])
        self.assertEqual((ties['tn'],ties['fn'],ties['accuracy'],ties['auroc']),(1,1,0.5,0.5))
        self.assertEqual(ties['precision'],0)
        self.assertAlmostEqual(ties['ece15'],0)

    def test_invalid_metric_inputs_fail(self):
        with self.assertRaises(ValueError): metrics([0,1],[0.1,float('nan')])
        with self.assertRaises(ValueError): metrics([0,1],[0.1,1.1])
        with self.assertRaises(ValueError): metrics([1,1],[0.2,0.9])

    def make_archive(self,directory,names):
        archive=Path(directory)/'fixture.zip'
        buffer=io.BytesIO()
        Image.new('RGB',(16,16),(20,100,150)).save(buffer,format='PNG')
        with zipfile.ZipFile(archive,'w') as package:
            for name in names:
                package.writestr(name,buffer.getvalue())
        return archive

    def test_manifest_labels_ids_and_order_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive=self.make_archive(temporary,['test/sdv4_imagenet/ai/b.png','test/sdv4_imagenet/nature/a.png'])
            records,counts=collect_records(archive,require_full=False)
            self.assertEqual([r['label'] for r in records],[0,1])
            self.assertEqual(counts[('SD_v1.4',0)],1)
            self.assertEqual(records,collect_records(archive,require_full=False)[0])
            with self.assertRaises(ValueError): collect_records(archive)

    def test_unexpected_archive_paths_are_not_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            archive=self.make_archive(temporary,['test/sdv4_imagenet/../a.png'])
            with self.assertRaises(ValueError): collect_records(archive,require_full=False)

    def test_existing_assets_are_verified_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'asset.bin'
            path.write_bytes(b'original')
            digest=hashlib.sha256(b'original').hexdigest()
            self.assertEqual(fetch_checked(path,'https://unused.invalid',digest,False),path)
            with self.assertRaises(ValueError): fetch_checked(path,'https://unused.invalid','0'*64,True)
            self.assertEqual(path.read_bytes(),b'original')
            with self.assertRaises(FileNotFoundError): fetch_checked(path.with_name('missing.bin'),'https://unused.invalid',digest,False)

if __name__=='__main__':
    unittest.main()
