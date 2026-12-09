from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qm9.learned_frames import FrameSelector
from qm9.models_pairwise import HybridEGNN, PairwiseSymAsymLayer, PairwiseSymAsymBottleneckLayer


def candidates():
    # Two complete matchings of K4, one padded frame, and a second empty graph.
    return {
        'rows': torch.tensor([0, 2, 0, 1]),
        'cols': torch.tensor([1, 3, 2, 3]),
        'frame_index': torch.tensor([0, 0, 1, 1]),
        'frame_mask': torch.tensor([[True, True, False], [False, False, False]]),
        'scores': torch.tensor([[3., 7., float('nan')], [0., 0., 0.]]),
    }


class LearnedFramesTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.h = torch.randn(8, 8)
        self.x = torch.randn(8, 3)
        self.candidates = candidates()

    def test_samples_one_valid_frame_and_has_straight_through_gradients(self):
        selector = FrameSelector(8, 4)
        probabilities = selector.probabilities(self.h, self.x, self.candidates)
        selected = selector(self.h, self.x, self.candidates)
        self.assertTrue(torch.isfinite(selected).all())
        torch.testing.assert_close(selected.sum(1), torch.tensor([1., 0.]))
        self.assertTrue(torch.equal(selected[~self.candidates['frame_mask']], torch.zeros(4)))
        self.assertTrue(torch.all((selected == 0) | (selected == 1)))
        torch.testing.assert_close(probabilities.sum(1), torch.tensor([1., 0.]))
        self.assertTrue(torch.equal(probabilities[~self.candidates['frame_mask']], torch.zeros(4)))
        (selected[0] * torch.tensor([0., 1., 2.])).sum().backward()
        self.assertGreater(selector.node_projection.weight.grad.abs().sum().item(), 0.)
        self.assertGreater(selector.score_mlp[-1].weight.grad.abs().sum().item(), 0.)

    def test_selector_uses_current_embeddings_and_distances(self):
        selector = FrameSelector(8, 4)
        original = selector.probabilities(self.h, self.x, self.candidates)
        changed_h = self.h.clone()
        changed_h[0] = torch.randn(8) * 3
        changed_x = self.x.clone()
        changed_x[0] *= 3
        self.assertFalse(torch.equal(
            original, selector.probabilities(changed_h, self.x, self.candidates)))
        self.assertFalse(torch.equal(
            original, selector.probabilities(self.h, changed_x, self.candidates)))

    def test_endpoint_swap_frame_reordering_and_rigid_motion(self):
        selector = FrameSelector(8, 4)
        original = selector.probabilities(self.h, self.x, self.candidates)
        swapped = dict(self.candidates, rows=self.candidates['cols'], cols=self.candidates['rows'])
        torch.testing.assert_close(selector.probabilities(self.h, self.x, swapped), original)
        reordered = dict(self.candidates, frame_index=1 - self.candidates['frame_index'],
                         scores=self.candidates['scores'][:, [1, 0, 2]])
        torch.testing.assert_close(
            selector.probabilities(self.h, self.x, reordered), original[:, [1, 0, 2]])
        rotation, _ = torch.linalg.qr(torch.randn(3, 3))
        torch.testing.assert_close(
            selector.probabilities(self.h, self.x @ rotation + 11, self.candidates), original)

    def test_hard_choice_updates_only_selected_matching(self):
        rows, cols = self.candidates['rows'], self.candidates['cols']
        selector = FrameSelector(8, 4).eval()
        selected = selector(self.h, self.x, self.candidates)
        self.assertTrue(torch.equal(selected[0], torch.nn.functional.one_hot(
            selected[0].argmax(), num_classes=selected.shape[1]).float()))
        self.assertEqual(selected[0].sum().item(), 1.)
        self.assertEqual(selected[1].sum().item(), 0.)
        selected_frame = selected[0].argmax().item()
        for layer in (PairwiseSymAsymLayer(8), PairwiseSymAsymBottleneckLayer(8, 4)):
            with self.subTest(layer=type(layer).__name__):
                start = selected_frame * 2
                chosen_rows = rows[start:start + 2]
                chosen_cols = cols[start:start + 2]
                expected = layer(self.h, self.x, chosen_rows, chosen_cols)
                output = layer(self.h, self.x, rows, cols,
                               edge_weights=selected.reshape(-1)[self.candidates['frame_index']])
                torch.testing.assert_close(output, expected)
                self.assertTrue(torch.equal(output[4:], self.h[4:]))
                swapped = layer(self.h, self.x, cols, rows,
                                edge_weights=selected.reshape(-1)[self.candidates['frame_index']])
                torch.testing.assert_close(output, swapped)

    def test_training_uses_st_candidates_but_eval_computes_only_chosen_frame(self):
        model = HybridEGNN(
            in_node_nf=3,
            in_edge_nf=0,
            hidden_nf=8,
            pairwise_nf=8,
            n_standard_layers=0,
            n_pairwise_layers=1,
            node_attr=0,
            frame_selection='learned_gumbel',
        )
        observed_edges = []
        handle = model.pairwise_0.register_forward_pre_hook(
            lambda _module, inputs: observed_edges.append((inputs[2].clone(), inputs[3].clone()))
        )
        args = (
            self.h[:, :3],
            self.x,
            torch.empty((2, 0), dtype=torch.long),
            None,
            torch.ones(8, 1),
            torch.empty((0, 1)),
            4,
        )
        try:
            model.train()
            model(*args, frame_candidates=self.candidates)
            self.assertEqual(observed_edges[-1][0].numel(), 4)

            model.eval()
            with torch.no_grad():
                model(*args, frame_candidates=self.candidates)
            selected_frame = model.last_frame_weights[0][0].argmax().item()
            self.assertTrue(torch.equal(
                observed_edges[-1][0], self.candidates['rows'][selected_frame * 2:(selected_frame + 1) * 2]))
            self.assertTrue(torch.equal(
                observed_edges[-1][1], self.candidates['cols'][selected_frame * 2:(selected_frame + 1) * 2]))
        finally:
            handle.remove()

    def test_legacy_checkpoint_mode_retains_soft_mixture(self):
        model = HybridEGNN(
            in_node_nf=3,
            in_edge_nf=0,
            hidden_nf=8,
            pairwise_nf=8,
            n_standard_layers=0,
            n_pairwise_layers=1,
            node_attr=0,
            frame_selection='legacy_soft_mixture',
        )
        model(
            self.h[:, :3], self.x, torch.empty((2, 0), dtype=torch.long), None,
            torch.ones(8, 1), torch.empty((0, 1)), 4,
            frame_candidates=self.candidates,
        )
        weights = model.last_frame_weights[0]
        self.assertTrue(torch.all((weights[0, :2] > 0) & (weights[0, :2] < 1)))
        self.assertEqual(weights[0, 2].item(), 0.)
        self.assertEqual(weights[1].sum().item(), 0.)

    def test_empty_edge_set_is_finite_identity(self):
        empty = dict(self.candidates, rows=torch.empty(0, dtype=torch.long),
                     cols=torch.empty(0, dtype=torch.long),
                     frame_index=torch.empty(0, dtype=torch.long))
        selector = FrameSelector(8)
        weights = selector(self.h, self.x, empty)
        self.assertTrue(torch.equal(weights, torch.zeros(2, 3)))
        result = PairwiseSymAsymLayer(8)(self.h, self.x, empty['rows'], empty['cols'],
                                        edge_weights=torch.empty(0))
        self.assertTrue(torch.equal(result, self.h))

    def test_both_requested_hybrid_widths_forward_backward(self):
        edges = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
        edges = torch.cat((edges, edges + 4), dim=1)
        for layer_type, width in (('sym_asym', 64), ('sym_asym_bottleneck', 128)):
            with self.subTest(layer_type=layer_type):
                model = HybridEGNN(3, 0, 128, 64, n_standard_layers=4, n_pairwise_layers=4,
                                   node_attr=0, pairwise_layer_type=layer_type,
                                   frame_selection='learned_gumbel')
                output = model(self.h[:, :3], self.x, edges, None, torch.ones(8, 1),
                               torch.ones(edges.shape[1], 1), 4,
                               frame_candidates=self.candidates)
                self.assertEqual(output.shape, (2,))
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(model.readout_nf, width)
                self.assertEqual(len(model.last_frame_weights), 4)
                for weights, probabilities in zip(
                        model.last_frame_weights, model.last_frame_probabilities):
                    self.assertTrue(torch.all((weights == 0) | (weights == 1)))
                    expected_count = self.candidates['frame_mask'].any(-1).float()
                    torch.testing.assert_close(weights.sum(-1), expected_count)
                    torch.testing.assert_close(probabilities.sum(-1), expected_count)
                output.square().sum().backward()
                for i in range(4):
                    selector = getattr(model, f'frame_selector_{i}')
                    self.assertGreater(selector.score_mlp[-1].weight.grad.abs().sum().item(), 0.)
                    self.assertTrue(torch.isfinite(selector.node_projection.weight.grad).all())
                # Tiny enough relative to the pairwise MLPs to remain inexpensive.
                selector_count = sum(p.numel() for p in model.frame_selector_0.parameters())
                self.assertLess(selector_count, 3000)

    def test_invalid_selection_options_fail_early(self):
        for temperature in (0., -1., float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'temperature'):
                FrameSelector(8, temperature=temperature)
        with self.assertRaisesRegex(ValueError, 'symmetric/asymmetric'):
            HybridEGNN(3, 0, 8, 4, frame_selection='learned_gumbel', pairwise_layer_type='egcl')

    def test_omitting_selection_preserves_fixed_schedule_without_selectors(self):
        edges = torch.cartesian_prod(torch.arange(4), torch.arange(4)).T
        edges = torch.cat((edges, edges + 4), dim=1)
        empty = torch.empty(0, dtype=torch.long)
        schedule = [
            (empty, empty, torch.empty(0, 1)),
            (torch.tensor([0, 2, 4, 6]), torch.tensor([1, 3, 5, 7]), torch.ones(4, 1)),
            (torch.tensor([0, 1, 4, 5]), torch.tensor([2, 3, 6, 7]), torch.ones(4, 1)),
        ]
        for layer_type in ('sym_asym', 'sym_asym_bottleneck'):
            with self.subTest(layer_type=layer_type):
                options = dict(n_standard_layers=1, n_pairwise_layers=2,
                               node_attr=0, pairwise_layer_type=layer_type)
                torch.manual_seed(73)
                default = HybridEGNN(3, 0, 8, 4, **options)
                torch.manual_seed(73)
                fixed = HybridEGNN(3, 0, 8, 4, frame_selection='fixed', **options)
                self.assertEqual(default.frame_selection, 'fixed')
                self.assertFalse(any(isinstance(module, FrameSelector)
                                     for module in default.modules()))
                self.assertEqual(default.state_dict().keys(), fixed.state_dict().keys())
                for name, value in default.state_dict().items():
                    self.assertTrue(torch.equal(value, fixed.state_dict()[name]), name)
                inputs = (self.h[:, :3], self.x, edges, None, torch.ones(8, 1),
                          torch.ones(edges.shape[1], 1), 4)
                with torch.no_grad():
                    actual = default(*inputs, sparse_edges_per_layer=schedule)
                    expected = fixed(*inputs, sparse_edges_per_layer=schedule)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertEqual(default.last_frame_weights, ())


if __name__ == '__main__':
    unittest.main()
