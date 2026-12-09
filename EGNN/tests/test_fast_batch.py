import unittest
import torch

from qm9.fast_batch import packed_dense_edges
from qm9.frame_candidates import FrameCandidateCache


class FastBatchTests(unittest.TestCase):
    def test_packed_order_and_nonbinary_weights(self):
        mask = torch.tensor([0., .5, 1., 0., 0., 0., 2., 0.]).reshape(-1, 1)
        (rows, cols), weights = packed_dense_edges(mask, 2, 'cpu')
        self.assertEqual(rows.tolist(), [0, 1, 3])
        self.assertEqual(cols.tolist(), [1, 0, 2])
        torch.testing.assert_close(weights.flatten(), torch.tensor([.5, 1., 2.]))

    def test_padded_cache_matches_flat_with_holes_and_reordered_samples(self):
        split = {
            'frame_pairs': torch.tensor([[[[0, 1], [-1, -1]], [[0, 2], [-1, -1]]],
                                         [[[0, 1], [-1, -1]], [[-1, -1], [-1, -1]]]], dtype=torch.int16),
            'frame_mask': torch.tensor([[True, True], [True, False]]),
            'scores': torch.tensor([[1., 2.], [3., 0.]]),
            'atom_counts': torch.tensor([3, 2]), 'raw_indices': torch.tensor([7, 4])}
        cache = FrameCandidateCache({'test': split}, {'max_frames': 2})
        mask = torch.tensor([[1, 0, 1, 0], [0, 1, 1, 1]])
        ids = torch.tensor([4, 7])
        flat = cache.assemble(ids, mask, 4, 'cpu', 'test')
        padded = cache.assemble(ids, mask, 4, 'cpu', 'test', padded=True)
        keep = padded['padded_pair_mask']
        for key in ('rows', 'cols'):
            torch.testing.assert_close(padded['padded_' + key][keep], flat[key])
        torch.testing.assert_close(padded['frame_mask'], flat['frame_mask'])
        torch.testing.assert_close(padded['scores'], flat['scores'])
        self.assertEqual(flat['rows'].tolist(), [0, 5, 5])
        self.assertEqual(flat['cols'].tolist(), [2, 6, 7])


if __name__ == '__main__':
    unittest.main()
