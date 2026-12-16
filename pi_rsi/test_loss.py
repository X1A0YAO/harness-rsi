"""Optional direct check against dense CPU tensor math. No model weights or optimizer."""
import importlib.util
import types
import unittest

from .local import logprobs


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class LossTest(unittest.TestCase):
    def test_cancelling_branches_skip_optimizer(self):
        import torch
        from unittest.mock import Mock, patch
        from .local import QwenPolicy
        from .config import Config
        policy = QwenPolicy.__new__(QwenPolicy)
        p = torch.tensor(1., requires_grad=True)
        policy.cfg, policy.device, policy.torch = Config(), "cpu", torch
        policy.net, policy._activate = Mock(), Mock()
        policy.net.named_parameters.return_value = [("p", p)]
        policy.params = {"engineer": {"p": p}}
        policy.versions, policy.optim = {"engineer": 0}, {"engineer": Mock()}
        sample = dict(role="engineer", version=0, sampled_logp=[-1.])
        with patch("pi_rsi.local.logprobs", side_effect=lambda *_: -p.reshape(1)):
            stats = policy.learn("engineer", [(sample, .5), (sample, -.5)])
        self.assertEqual(stats["weighted_branch_norms"], {"A": .5, "B": .5})
        self.assertFalse(stats["updated"])
        policy.optim["engineer"].step.assert_not_called()

    def test_response_gradient_and_mentor_mask(self):
        import torch
        torch.set_num_threads(1)
        x = (torch.arange(20*9, dtype=torch.float64).reshape(20, 9)*.07).sin().requires_grad_()
        def hidden(input_ids, use_cache):
            return types.SimpleNamespace(last_hidden_state=x[input_ids])
        fake = types.SimpleNamespace(model=hidden, lm_head=lambda u: u)
        sample = dict(prompt_ids=[1, 2, 3], response_ids=[2, 4, 1, 5]*9)
        actual = logprobs(torch, fake, sample, "cpu", .8)
        reference = (x[[3]+sample["response_ids"][:-1]].float()/.8).log_softmax(-1)
        expected = reference[torch.arange(36), sample["response_ids"]]
        torch.testing.assert_close(actual, expected)
        g, = torch.autograd.grad(-actual.sum(), x)
        direct, = torch.autograd.grad(-expected.sum(), x)
        torch.testing.assert_close(g, direct)
        sample.update(response_ids=[7], allowed=[1, 7, 2], index=1)
        choice = logprobs(torch, fake, sample, "cpu", .8)
        grad, = torch.autograd.grad(.15*choice.sum(), x)
        self.assertGreater(float(grad[3, 7]), 0.)
        self.assertEqual(int(torch.count_nonzero(grad)), 3)
