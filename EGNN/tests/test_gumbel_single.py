from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qm9.learned_frames import FrameSelector, single_frame_pair_update
from qm9.models_pairwise import HybridEGNN, PairwiseSymAsymLayer, PairwiseSymAsymBottleneckLayer
from test_learned_frames import candidates
import run_learned_frame_experiments as runner
from run_gumbel_single_experiments import DEFAULTS


class GumbelSingleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.h = torch.randn(8, 8)
        self.x = torch.randn(8, 3)
        self.candidates = candidates()

    def test_odd_matching_leaves_unmatched_nodes_unchanged(self):
        # Two nonempty molecules choose different classes; an odd molecule
        # necessarily leaves one real atom unmatched.
        c = {'rows': torch.tensor([0, 0, 3, 4]), 'cols': torch.tensor([1, 2, 4, 5]),
             'frame_index': torch.tensor([0, 1, 2, 3])}
        selection = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        layer = PairwiseSymAsymLayer(8)
        actual = single_frame_pair_update(layer, self.h, self.x, c, selection)
        expected = layer(self.h, self.x, torch.tensor([0, 4]), torch.tensor([1, 5]))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual[[2, 3, 6, 7]], self.h[[2, 3, 6, 7]]))

    def test_round_robin_cache_is_a_ranked_complete_partition(self):
        from qm9.frame_candidates import _build_split
        for n in (3, 4, 9):
            charges = torch.ones(1, n, dtype=torch.long)
            charges[0, 0] = 6
            positions = torch.randn(1, n, 3)
            split = _build_split(charges, positions, 10, 'round_robin_mass', 3)
            frames = split['frame_pairs'][0][split['frame_mask'][0]]
            pairs = set()
            for frame in frames:
                self.assertEqual(frame.numel(), len(torch.unique(frame)))
                for left, right in frame.tolist():
                    self.assertNotIn((left, right), pairs)
                    pairs.add((left, right))
            self.assertEqual(len(pairs), n * (n - 1) // 2)
            scores = split['scores'][0][split['frame_mask'][0]]
            self.assertTrue(torch.all(scores[:-1] >= scores[1:]))

    def test_only_chosen_edges_execute_legacy_update_and_selector_learns(self):
        for layer in (PairwiseSymAsymLayer(8), PairwiseSymAsymBottleneckLayer(8, 4)):
            for training in (True, False):
                with self.subTest(layer=type(layer).__name__, training=training):
                    selector = FrameSelector(8, 4).train(training)
                    weights = selector(self.h, self.x, self.candidates)
                    keep = weights.flatten()[self.candidates['frame_index']].detach().bool()
                    rows, cols = self.candidates['rows'][keep], self.candidates['cols'][keep]
                    expected = layer(self.h, self.x, rows, cols)
                    counts = []
                    hook = layer.f_s.register_forward_pre_hook(
                        lambda module, inputs: counts.append(len(inputs[0])))
                    with patch('qm9.models_pairwise.weighted_pair_update',
                               side_effect=AssertionError('Weighted updates are forbidden')):
                        actual = single_frame_pair_update(
                            layer, self.h, self.x, self.candidates, weights)
                    hook.remove()
                    self.assertEqual(counts, [2])  # one matching, not four candidate edges
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(actual[4:], self.h[4:]))
                    if training:
                        actual.square().sum().backward()
                        grad = selector.score_mlp[-1].weight.grad
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertGreater(grad.abs().sum().item(), 0)

    def test_full_hybrid_is_identical_to_replaying_selected_fixed_schedule(self):
        # Replay all four selected matchings through the actual fixed-mode model.
        for layer_type in ('sym_asym', 'sym_asym_bottleneck'):
            for training in (True, False):
                with self.subTest(layer=layer_type, training=training):
                    options = dict(n_standard_layers=4, n_pairwise_layers=4,
                                   node_attr=0, pairwise_layer_type=layer_type)
                    model = HybridEGNN(3, 0, 128, 64,
                                      frame_selection='learned_gumbel_single', **options).train(training)
                    fixed = HybridEGNN(3, 0, 128, 64, **options).train(training)
                    fixed.load_state_dict({k: v for k, v in model.state_dict().items()
                                           if not k.startswith('frame_selector_')})
                    edges = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
                    edges = torch.cat((edges, edges + 4), 1)
                    args = (self.h[:, :3], self.x, edges, None,
                            torch.ones(8, 1), torch.ones(edges.shape[1], 1), 4)
                    observed = []
                    hooks = [getattr(model, f'pairwise_{i}').register_forward_pre_hook(
                        lambda module, inputs: observed.append(len(inputs[2]))) for i in range(4)]
                    with patch('qm9.models_pairwise.weighted_pair_update',
                               side_effect=AssertionError('No weighted average allowed')):
                        actual = model(*args, frame_candidates=self.candidates)
                    for hook in hooks:
                        hook.remove()
                    self.assertEqual(observed, [2] * 4)
                    empty = torch.empty(0, dtype=torch.long)
                    schedule = [(empty, empty, None)] * 4
                    for weights in model.last_frame_weights:
                        self.assertTrue(torch.all((weights == 0) | (weights == 1)))
                        self.assertEqual(weights[0].sum().item(), 1)
                        self.assertEqual(weights[1].sum().item(), 0)
                        keep = weights.flatten()[self.candidates['frame_index']].bool()
                        schedule.append((self.candidates['rows'][keep], self.candidates['cols'][keep], None))
                    expected = fixed(*args, sparse_edges_per_layer=schedule)
                    self.assertTrue(torch.equal(actual, expected))
                    if training:
                        actual.square().sum().backward()
                        for i in range(4):
                            grad = getattr(model, f'frame_selector_{i}').score_mlp[-1].weight.grad
                            self.assertTrue(torch.isfinite(grad).all())
                            self.assertGreater(grad.abs().sum().item(), 0)

    def test_requested_launch_parameters(self):
        args = runner.parse_args(DEFAULTS + ['--dry-run'])
        for gpu, seed, layer in [('4060', '2', 'sym_asym'), ('5070', '3', 'sym_asym_bottleneck')]:
            command = runner.training_command(args, gpu)
            expected = {'--frame_selection': 'learned_gumbel_single',
                        '--decomposition_method': 'round_robin_mass',
                        '--seed': seed, '--pairwise_layer_type': layer,
                        '--epochs': '1000', '--batch_size': '96', '--lr': '0.001',
                        '--nf': '128', '--nf_sparse': '64', '--report_every_epochs': '100'}
            for flag, value in expected.items():
                self.assertEqual(command[command.index(flag) + 1], value)


if __name__ == '__main__':
    unittest.main()
