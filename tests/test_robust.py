import unittest
import numpy as np
import torch
import torch.nn.functional as F
import robust
torch.set_num_threads(2);robust.device=torch.device('cpu')
class Tests(unittest.TestCase):
    def test_flat_rgb_and_gray_shapes(self):
        self.assertEqual(robust.infer_image_shape(np.zeros((2,3072))),(3,32,32))
        self.assertEqual(robust.infer_image_shape(np.zeros((2,784))),(1,28,28))
        self.assertEqual(tuple(robust.to_tensor_X(np.zeros((2,28,28)),(1,28,28)).shape),(2,1,28,28))
        with self.assertRaises(ValueError):robust.infer_image_shape(np.zeros((2,17)))
    def test_identity_transition_equals_ce(self):
        z=torch.tensor([[.2,.4,-.1],[.7,-.3,.1]],requires_grad=True);y=torch.tensor([1,0]);actual=robust.ForwardCorrectionCE(torch.eye(3))(z,y);self.assertTrue(torch.allclose(actual,F.cross_entropy(z,y),atol=1e-6));actual.backward();self.assertTrue(torch.isfinite(z.grad).all())
    def test_invalid_transition(self):
        with self.assertRaises(ValueError):robust.ForwardCorrectionCE(torch.ones(3,3))
    def test_projection(self):
        row=robust.project_row_with_diag_floor(np.array([-.1,.3,2.]),0,.15);self.assertAlmostEqual(row.sum(),1.);self.assertTrue((row>=0).all());self.assertGreaterEqual(row[0],.15-1e-9)
    def test_positive_temperature(self):
        s=robust.TempScaler()
        with torch.no_grad():s.log_t.fill_(-20)
        self.assertGreater(s.t.item(),0);self.assertTrue(torch.isfinite(s(torch.ones(2,3))).all())
    def test_sce_backward(self):
        z=torch.randn(4,3,requires_grad=True);loss=robust.SCELoss()(z,torch.tensor([0,1,2,0]));loss.backward();self.assertTrue(torch.isfinite(z.grad).all())
    def test_fold_isolation(self):
        x=np.arange(36,dtype=float).reshape(12,3);y=np.tile([0,1],6);folds,xt=robust.make_kfold_splits(x,y,x[:2],n_splits=3,for_model='fnn');self.assertEqual(len(folds),3);self.assertFalse(np.allclose(folds[0]['X_test'],folds[1]['X_test']))
        for fold in folds:self.assertEqual(len(fold['X_train'])+len(fold['X_val']),12);np.testing.assert_allclose(fold['X_train'].mean(axis=0),0,atol=1e-6)
if __name__=='__main__':unittest.main()
