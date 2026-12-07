import unittest
from integration.e7d_pilot_perturbations import check_rows,parity
class ValidationChecks(unittest.TestCase):
    def test_only_fixed_balanced_validation(self):
        rows=[{'path':str(i),'label':i%2} for i in range(200)]
        groups={'train':[], 'validation':rows}
        self.assertEqual(check_rows(groups,rows),rows)
        with self.assertRaises(ValueError):check_rows(dict(groups,test=rows),rows)
        with self.assertRaises(ValueError):check_rows(groups,rows[:-1])
        with self.assertRaises(ValueError):check_rows(dict(groups,validation=rows[:-1]+[rows[0]]),rows)
    def test_clean_parity_reports_and_rejects_wrong_identity(self):
        pred=[dict(relative_path='x',label=1,score_ai=.8)]
        old=[dict(relative_path='x',label='1',score_ai='.8',split='validation')]
        self.assertEqual(parity(pred,old)['max_absolute_error'],0)
        pred[0]['score_ai']=.4
        self.assertEqual(parity(pred,old)['threshold_disagreements'],1)
        pred[0]['relative_path']='y'
        with self.assertRaises(ValueError):parity(pred,old)
