import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'GPU/research training environment requires torch; lightweight CI skips model tests')
class PredictorTests(unittest.TestCase):
    def test_shared_rollout_and_terminal_gradient_reach_first_state(self):
        from phoneme_embeddings.compositional import SharedPredictor
        torch.manual_seed(17);model=SharedPredictor(3,2,width=8,depth=2,bottleneck=4)
        z=torch.randn(2,3,requires_grad=True);actions=torch.tensor([[0,1],[1,0]])
        final,states=model(z,actions,return_states=True)
        torch.testing.assert_close(final,model.step(model.step(z,actions[:,0]),actions[:,1]))
        states[0].retain_grad();(final**2).mean().backward()
        self.assertGreater(float(states[0].grad.abs().sum()),0.)
        self.assertGreater(float(model.input.weight.grad.abs().sum()),0.)
        self.assertEqual(len([p for name,p in model.named_parameters() if name=='input.weight']),1)

    def test_no_action_and_empty_sequence(self):
        from phoneme_embeddings.compositional import SharedPredictor
        model=SharedPredictor(3,2,width=8,depth=0,conditional=False)
        z=torch.ones(2,3)
        torch.testing.assert_close(model(z,torch.tensor([[0,1],[1,0]])),model(z,torch.tensor([[1,0],[0,1]])))
        torch.testing.assert_close(model(z,torch.empty((2,0),dtype=torch.long)),z)
