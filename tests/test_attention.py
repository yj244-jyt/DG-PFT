"""CPU semantic checks using a dense reference implementation of sparse products."""
import unittest
from unittest.mock import patch
import torch
from basicsr.archs import pft_arch
from basicsr.archs.dg_pft_arch import DGPFT, DG_PFTReverseCrossAttention


class DenseQK:
    @staticmethod
    def apply(a, b, index):
        return (a @ b).gather(-1, index.long())


class DenseAV:
    @staticmethod
    def apply(a, b, index):
        dense = a.new_zeros(a.shape[0], a.shape[1], b.shape[1]).scatter(-1, index.long(), a)
        return dense @ b


def small_model(cls=DGPFT):
    return cls(upscale=4, in_chans=3, img_size=32, embed_dim=8, depths=[2],
               num_heads=2, num_topk=[1024, 16], window_size=32, convffn_kernel_size=3,
               img_range=1., mlp_ratio=1, upsampler='pixelshuffledirect',
               resi_connection='1conv', attention_heads=2, attention_window=8,
               gamma_init=0.25, freeze_pft=False)


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_gate_identity_and_detached_reference(self):
        torch.manual_seed(7)
        network = small_model().train()
        low = torch.rand(1, 3, 25, 27)
        reference = torch.rand(1, 3, 100, 108, requires_grad=True)
        with patch.object(pft_arch, 'SMM_QmK', DenseQK), patch.object(pft_arch, 'SMM_AmV', DenseAV):
            with torch.no_grad():
                saved = network.gamma.clone()
                network.gamma.zero_()
                torch.testing.assert_close(network(low, reference), network(low, None), atol=0, rtol=0)
                network.gamma.copy_(saved)
            result = network(low, reference)
            self.assertEqual(result.shape, (1, 3, 100, 108))
            result.square().mean().backward()
        self.assertIsNone(reference.grad)
        self.assertGreater(network.gamma.grad.abs().sum().item(), 0)
        self.assertGreater(network.reference_encoder[0].weight.grad.abs().sum().item(), 0)

    def test_reverse_attention_swaps_roles(self):
        torch.manual_seed(8)
        forward = small_model()
        reverse = small_model(DG_PFTReverseCrossAttention)
        reverse.load_state_dict(forward.state_dict(), strict=True)
        feature, reference = torch.randn(1, 8, 16, 16), torch.randn(1, 8, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(reverse._window_cross_attention(feature, reference),
                                       forward._window_cross_attention(reference, feature))


if __name__ == '__main__':
    unittest.main()
