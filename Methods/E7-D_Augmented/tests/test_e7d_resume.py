import unittest
from integration.e7d_resume import compatible_runtime

class ResumeCompatibilityTests(unittest.TestCase):
    def runtime(self):
        return dict(platform='Linux-5.15.0-1109-nvidia-x86_64-with-glibc2.35',torch='2.5.1+cu121',cuda_available=True,python='3.11.5')
    def test_identical_runtime_unchanged(self):
        old=self.runtime();new,diff=compatible_runtime(old,dict(old));self.assertEqual(new,old);self.assertEqual(diff,{})
    def test_only_confirmed_kernel_change_allowed(self):
        old=self.runtime();actual=dict(old,platform='Linux-5.15.0-1115-nvidia-x86_64-with-glibc2.35')
        normalized,diff=compatible_runtime(old,actual)
        self.assertEqual(normalized,old);self.assertEqual(set(diff),{'platform'});self.assertNotEqual(actual,old)
    def test_torch_change_rejected(self):
        old=self.runtime()
        with self.assertRaises(ValueError):compatible_runtime(old,dict(old,torch='2.6.0'))
    def test_cuda_unavailable_rejected(self):
        old=self.runtime()
        with self.assertRaises(ValueError):compatible_runtime(old,dict(old,cuda_available=False))
    def test_unknown_platform_rejected(self):
        old=self.runtime()
        with self.assertRaises(ValueError):compatible_runtime(old,dict(old,platform='Linux-6.8-unknown'))
    def test_added_runtime_field_rejected(self):
        old=self.runtime()
        with self.assertRaises(ValueError):compatible_runtime(old,dict(old,extra='new'))

class WrapperAuditTests(unittest.TestCase):
    def test_dispatch_records_actual_runtime_without_rewriting_run(self):
        import json,sys,tempfile
        from pathlib import Path
        from unittest.mock import patch
        from integration import e7d_resume
        from integration.local_validation import sha
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'last.pth').write_bytes(b'mock-only; never deserialized')
            old=ResumeCompatibilityTests().runtime()
            saved=dict(model='E7-D',runtime=old,runner_sha256=sha(e7d_resume.e7d_train.__file__))
            raw=json.dumps(saved).encode();(out/'run.json').write_bytes(raw)
            current=dict(old,platform='Linux-5.15.0-1115-nvidia-x86_64-with-glibc2.35')
            def check_dispatch():
                self.assertEqual(e7d_resume.e7d_train.environment(),old)
            with patch.object(sys,'argv',['e7d_resume','--output',str(out),'--resume']),patch.object(e7d_resume,'environment',return_value=current),patch.object(e7d_resume.e7d_train,'main',side_effect=check_dispatch) as main:
                e7d_resume.main();main.assert_called_once()
            self.assertEqual((out/'run.json').read_bytes(),raw)
            events=list(out.glob('resume_compatibility_*.json'));self.assertEqual(len(events),1)
            event=json.loads(events[0].read_text());self.assertEqual(event['actual_runtime'],current)
            self.assertEqual(event['original_runtime'],old)

if __name__=='__main__':unittest.main()
