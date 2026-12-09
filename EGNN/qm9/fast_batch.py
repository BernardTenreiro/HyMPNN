"""Batch preparation that preserves the original dense message-passing graph."""
import torch


def packed_dense_edges(edge_mask, n_nodes, device):
    """Omit masked edges before running their MLPs; retain original edge order.

    Run on the CPU collated mask, before its device transfer. Using CPU nonzero
    here avoids a GPU synchronization and leaves no variable-length GPU work.
    The original floating edge weights are retained, including nonbinary ones.
    """
    if edge_mask.device.type != 'cpu':
        raise ValueError('Pack the collated CPU mask before moving it to CUDA.')
    weights = edge_mask.reshape(-1)
    slots = torch.nonzero(weights, as_tuple=False).reshape(-1)
    graph = torch.div(slots, n_nodes * n_nodes, rounding_mode='floor')
    row = torch.div(slots, n_nodes, rounding_mode='floor') % n_nodes + graph * n_nodes
    col = slots % n_nodes + graph * n_nodes
    indices = torch.stack((row, col)).to(device, non_blocking=True)
    return (indices[0], indices[1]), weights[slots, None].to(
        device, dtype=torch.float32, non_blocking=True)
