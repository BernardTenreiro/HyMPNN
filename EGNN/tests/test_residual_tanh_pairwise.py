"""Tests for the fixed/learnable-k selected-pair tanh interactions."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qm9.models_pairwise import PairwiseResidualTanhDifferenceBottleneckLayer


class ResidualTanhPairwiseTests(unittest.TestCase):
    def test_difference_is_one_plus_k_tanh_for_fixed_and_learnable_k(self):
        torch.manual_seed(29)
        h = torch.randn(4, 6)
        x = torch.randn(4, 3)
        rows, cols = torch.tensor([0, 2]), torch.tensor([1, 3])
        for learnable in (False, True):
            with self.subTest(learnable_k=learnable):
                layer = PairwiseResidualTanhDifferenceBottleneckLayer(
                    hidden_nf=6, pairwise_nf=4, learnable_k=learnable).eval()
                out = layer(h, x, rows, cols)
                radial = (x[rows] - x[cols]).square().sum(dim=-1, keepdim=True)
                h_s, d = h[rows] + h[cols], h[rows] - h[cols]
                gate = layer.gate_values(h_s, d.abs(), radial)
                torch.testing.assert_close(out[rows] - out[cols], (1. + layer.k * gate) * d)
                self.assertEqual(isinstance(layer.k, torch.nn.Parameter), learnable)


if __name__ == '__main__':
    unittest.main()
