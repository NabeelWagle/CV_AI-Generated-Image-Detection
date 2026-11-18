import unittest
import hashlib
from PIL import Image
import test_online_training as fixtures
from integration.online_training import TrainingPolicy, OnlineTrainingFeatures

class FallbackTests(unittest.TestCase):
    def test_only_assigned_resolution_falls_back_and_logs_dimensions(self):
        f=fixtures.OnlineTests();f.setUp()
        try:
            path=f.root/'sd/train/nature/0.png'
            Image.new('RGB',(140,87),'red').save(path)
            f.manifest['train'][0]['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            for name in ('clean','jpeg','blur','resolution'):
                p=TrainingPolicy([dict(probability=1,corruption=dict(name=name))],42,'clean_fallback')
                d=OnlineTrainingFeatures(f.manifest,'/original',f.root,fixtures.MockEncoder(),p)
                with d.processed(0) as image:self.assertEqual(image.size,(140,87))
                self.assertEqual(d.last_transform['assigned_condition'],name)
                self.assertEqual(d.last_transform['executed_condition'],'clean' if name=='resolution' else name)
                self.assertEqual(bool(d.last_transform['fallback_reason']),name=='resolution')
                self.assertEqual((d.last_transform['width'],d.last_transform['height']),(140,87))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),f.manifest['train'][0]['sha256'])
        finally:f.doCleanups()
