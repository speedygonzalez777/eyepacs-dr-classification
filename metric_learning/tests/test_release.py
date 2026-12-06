import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from metric_learning.evaluation.metrics import signal_table, summarize
from metric_learning.models.b0 import Deployment, ENDPOINTS
from metric_learning.training.data import disjoint, sample_schedule
from metric_learning.training.train import lr_factor, supervised_contrastive


class ReleaseSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_deployments(self):
        rgb = torch.rand(2,3,64,64)
        field = torch.ones(2,64,64,dtype=torch.bool)
        with torch.inference_mode():
            for kind,expected in [('neural',4797057),('descriptor',4015234)]:
                model = Deployment(kind).eval()
                self.assertEqual(sum(v.numel() for v in model.parameters()),expected)
                p,s,y,decision = model(rgb,field)
                torch.testing.assert_close(p.sum(1),torch.ones(2))
                torch.testing.assert_close(s[:,0],1-p[:,0])
                self.assertEqual(decision.shape,(2,len(ENDPOINTS)))
                self.assertTrue(torch.equal(y,p.argmax(1)))
                self.assertEqual(model.embed(rgb,field,1280).shape,(2,1280))
                if kind=='descriptor':
                    with self.assertRaises(ValueError):
                        model.embed(rgb,field,256)
                else:
                    z=model.embed(rgb,field,256)
                    torch.testing.assert_close(z.norm(dim=1),torch.ones(2))

    def test_binary_and_grade_metrics(self):
        y=np.arange(5)
        p=np.eye(5)*.8+.04
        q=np.array([.1,.9,.4,.5,.5])
        stats=summarize(y,p,signal_table(p,q),np.full(len(ENDPOINTS),.5))
        self.assertEqual(stats['any_dr']['auc'],stats['auc_decomposition'])
        self.assertEqual(stats['dr01']['f1'],1.)
        self.assertEqual(stats['five_grade']['qwk'],1.)
        self.assertEqual(stats['five_grade']['weighted_f1'],1.)

    def test_patient_sampling(self):
        frame=pd.DataFrame({'patient_id':[str(i) for i in range(25)],'level':np.repeat(np.arange(5),5)})
        a=sample_schedule(frame,[2]*5,12,105)
        np.testing.assert_array_equal(a,sample_schedule(frame,[2]*5,12,105))
        for batch in a:
            self.assertEqual(frame.patient_id.iloc[batch].nunique(),10)
            np.testing.assert_array_equal(np.bincount(frame.level.iloc[batch]),[2]*5)
        with self.assertRaises(ValueError):
            disjoint(frame.iloc[:5],frame.iloc[4:8])

    def test_supcon_objective_anchors(self):
        batch=F.normalize(torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]],requires_grad=True),dim=1)
        loss=supervised_contrastive(batch,torch.tensor([0,0,1,1]),.1)
        torch.testing.assert_close(loss,torch.log(torch.tensor(1+2*np.exp(-10),dtype=torch.float32)),atol=5e-7,rtol=0.)
        loss.backward()
        self.assertEqual(lr_factor(119,120,10000),1.)


if __name__ == '__main__':
    unittest.main()
