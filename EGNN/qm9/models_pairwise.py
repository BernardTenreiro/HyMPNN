from models.gcl import E_GCL, unsorted_segment_sum
import torch
from torch import nn
from torch.nn import functional as F
from typing import Dict, List, Tuple
import hashlib
import time

import numpy as np
from qm9.learned_frames import FrameSelector, weighted_pair_update, single_frame_pair_update


class E_GCL_mask(E_GCL):
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0, nodes_attr_dim=0,
                 act_fn=nn.ReLU(), recurrent=True, coords_weight=1.0, attention=False):
        E_GCL.__init__(self, input_nf, output_nf, hidden_nf, edges_in_d=edges_in_d,
                        nodes_att_dim=nodes_attr_dim, act_fn=act_fn, recurrent=recurrent,
                        coords_weight=coords_weight, attention=attention)
        del self.coord_mlp
        self.act_fn = act_fn

    def forward(self, h, edge_index, coord, node_mask, edge_mask,
                edge_attr=None, node_attr=None, n_nodes=None, radial=None,
                fast_path=False):
        row, col = edge_index
        if radial is None:
            radial, _ = self.coord2radial(edge_index, coord)
        if fast_path:
            # Distribute the first affine map over its concatenated inputs.
            # Node projections are shared by every incident edge; the learned
            # matrix, bias, nonlinearities and attention are unchanged.
            first = self.edge_mlp[0]
            width = h.shape[-1]
            source = F.linear(h, first.weight[:, :width])
            target = F.linear(h, first.weight[:, width:2 * width])
            geometry = radial if edge_attr is None else torch.cat((radial, edge_attr), dim=-1)
            edge_feat = source[row] + target[col]
            edge_feat = edge_feat + F.linear(geometry, first.weight[:, 2 * width:], first.bias)
            for index in range(1, len(self.edge_mlp)):
                edge_feat = self.edge_mlp[index](edge_feat)
            if self.attention:
                edge_feat = edge_feat * self.att_mlp(edge_feat)
        else:
            edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)
        edge_feat = edge_feat * edge_mask
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)
        return h, coord, edge_attr


class E_GCL_mask_signed_push(E_GCL_mask):
    """Ordinary EGNN update plus a normalized dense signed-push residual.

    The EGNN message, aggregation, and node MLP are inherited unchanged. A
    separate branch forms symmetric edge context ``[h_i+h_j, |h_i-h_j|, r]``
    and adds a degree-normalized, antisymmetric residual. Setting
    ``push_scale`` to zero recovers E_GCL_mask exactly.
    """
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0,
                 nodes_attr_dim=0, act_fn=nn.SiLU(), recurrent=True,
                 coords_weight=1.0, attention=False, push_nf=64,
                 push_activation='tanh', push_k_mode='edgewise',
                 push_scale_initial=0.05):
        super().__init__(input_nf, output_nf, hidden_nf, edges_in_d,
                         nodes_attr_dim, act_fn, recurrent, coords_weight,
                         attention)
        if push_activation not in ('tanh', 'softsign'):
            raise ValueError('push_activation must be tanh or softsign.')
        if push_k_mode not in ('edgewise', 'global'):
            raise ValueError('push_k_mode must be edgewise or global.')
        context_nf = 2 * input_nf + 1
        self.push_context = nn.Sequential(nn.Linear(context_nf, push_nf), nn.SiLU())
        self.push_value = nn.Linear(push_nf, input_nf)
        self.push_attention = nn.Linear(push_nf, 1)
        # Always construct this head so branch initialization remains matched
        # across edgewise/global-k ablations. It is unused for global k.
        self.push_k_head = nn.Linear(push_nf, 1)
        self.push_k = nn.Parameter(torch.ones(()))
        self.push_k_mode = push_k_mode
        self.push_nonlin = nn.Tanh() if push_activation == 'tanh' else nn.Softsign()
        self.push_scale = nn.Parameter(torch.tensor(float(push_scale_initial)))

    def forward(self, h, edge_index, coord, node_mask, edge_mask,
                edge_attr=None, node_attr=None, n_nodes=None, radial=None,
                fast_path=False):
        h_before = h
        h_base, coord, edge_attr = super().forward(
            h, edge_index, coord, node_mask, edge_mask, edge_attr=edge_attr,
            node_attr=node_attr, n_nodes=n_nodes, radial=radial,
            fast_path=fast_path)
        row, col = edge_index
        if radial is None:
            radial = (coord[row] - coord[col]).square().sum(dim=-1, keepdim=True)
        difference = h_before[row] - h_before[col]
        context = torch.cat((h_before[row] + h_before[col], difference.abs(), radial), dim=-1)
        context = self.push_context(context)
        attention = torch.sigmoid(self.push_attention(context))
        k = torch.tanh(self.push_k_head(context)) if self.push_k_mode == 'edgewise' else self.push_k
        messages = attention * k * self.push_nonlin(self.push_value(context)) * difference
        aggregate = torch.zeros_like(h_before).index_add_(0, row, messages)
        normalizer = h_before.new_zeros((h_before.shape[0], 1)).index_add_(0, row, attention)
        push = aggregate / normalizer.clamp_min(1.0)
        return (h_base + self.push_scale * push) * node_mask, coord, edge_attr


class EGNN(nn.Module):
    """Standard EGNN"""
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu',
                 act_fn=nn.SiLU(), n_layers=4, coords_weight=1.0,
                 attention=False, node_attr=1):
        super(EGNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.device = device
        self.n_layers = n_layers
        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        self.node_attr = node_attr
        n_node_attr = in_node_nf if node_attr else 0
        for i in range(n_layers):
            self.add_module("gcl_%d" % i, E_GCL_mask(
                self.hidden_nf, self.hidden_nf, self.hidden_nf,
                edges_in_d=in_edge_nf, nodes_attr_dim=n_node_attr,
                act_fn=act_fn, recurrent=True,
                coords_weight=coords_weight, attention=attention))
        self.node_dec = nn.Sequential(nn.Linear(self.hidden_nf, self.hidden_nf),
                                      act_fn, nn.Linear(self.hidden_nf, self.hidden_nf))
        self.graph_dec = nn.Sequential(nn.Linear(self.hidden_nf, self.hidden_nf),
                                       act_fn, nn.Linear(self.hidden_nf, 1))
        self.to(self.device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes,
                charges=None, sparse_edges_per_layer=None):
        h = self.embedding(h0)
        for i in range(self.n_layers):
            if self.node_attr:
                h, _, _ = self._modules["gcl_%d" % i](h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=h0, n_nodes=n_nodes)
            else:
                h, _, _ = self._modules["gcl_%d" % i](h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=None, n_nodes=n_nodes)
        h = self.node_dec(h)
        h = h * node_mask
        h = h.view(-1, n_nodes, self.hidden_nf)
        h = torch.sum(h, dim=1)
        pred = self.graph_dec(h)
        return pred.squeeze(1)

###############################################################################
# Pairwise E_GCL
###############################################################################

class PairwiseEGCL(nn.Module):
    """
    Sparse/pairwise version of E_GCL.

    Performs the same message-passing operations as E_GCL, but only on
    the selected node pairs given by `rows` and `cols`.

    For every selected pair (i, j), both directed edges are evaluated:

        i -> j
        j -> i

    Thus the pairwise layer preserves the same directional message-passing
    structure as the standard EGNN.

    Coordinates are not updated, matching E_GCL_mask.
    """

    def __init__(
        self,
        input_nf,
        output_nf,
        hidden_nf,
        edges_in_d=0,
        nodes_attr_dim=0,
        act_fn=nn.SiLU(),
        recurrent=True,
        attention=False
    ):
        super(PairwiseEGCL, self).__init__()

        input_edge = input_nf * 2

        self.hidden_nf = hidden_nf
        self.recurrent = recurrent
        self.attention = attention

        # Same edge MLP as E_GCL
        self.edge_mlp = nn.Sequential(
            nn.Linear(
                input_edge + 1 + edges_in_d,
                hidden_nf
            ),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn
        )

        # Same node MLP as E_GCL
        self.node_mlp = nn.Sequential(
            nn.Linear(
                hidden_nf + input_nf + nodes_attr_dim,
                hidden_nf
            ),
            act_fn,
            nn.Linear(hidden_nf, output_nf)
        )

        # Same attention mechanism as E_GCL
        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid()
            )

    def edge_model(self, source, target, radial, edge_attr=None):

        if edge_attr is None:
            out = torch.cat(
                [source, target, radial],
                dim=1
            )
        else:
            out = torch.cat(
                [source, target, radial, edge_attr],
                dim=1
            )

        out = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val

        return out

    def forward(
        self,
        h,
        x,
        rows,
        cols,
        node_attr=None,
        edge_attr=None
    ):
        """
        Args:
            h:
                (total_nodes, hidden_nf)

            x:
                (total_nodes, 3)

            rows:
                (num_pairs,) first node of each selected pair

            cols:
                (num_pairs,) second node of each selected pair

            node_attr:
                (total_nodes, nodes_attr_dim)

            edge_attr:
                Optional edge attributes for selected pairs.

        Returns:
            h_updated:
                Updated node features.

        Notes:
            rows/cols are assumed to form a matching, so every node
            participates in at most one selected pair.
        """

        if rows.size(0) == 0:
            return h

        # ============================================================
        # Coordinates / radial
        # ============================================================

        coord_diff = x[rows] - x[cols]

        radial = torch.sum(
            coord_diff ** 2,
            dim=1,
            keepdim=True
        )

        # ============================================================
        # Forward direction: i -> j
        #
        # Same as:
        # edge_model(h[row], h[col], radial)
        # ============================================================

        h_i = h[rows]
        h_j = h[cols]

        edge_ij = self.edge_model(
            h_i,
            h_j,
            radial,
            edge_attr
        )

        # ============================================================
        # Reverse direction: j -> i
        #
        # Same as:
        # edge_model(h[col], h[row], radial)
        # ============================================================

        edge_ji = self.edge_model(
            h_j,
            h_i,
            radial,
            edge_attr
        )

        # ============================================================
        # Node updates
        #
        # In E_GCL:
        #
        # row, col = edge_index
        # agg = unsorted_segment_sum(edge_attr, row, ...)
        #
        # Here:
        #
        # i receives edge_ji
        # j receives edge_ij
        #
        # because messages are aggregated according to the destination.
        # ============================================================

        if node_attr is not None:
            node_attr_i = node_attr[rows]
            node_attr_j = node_attr[cols]
        else:
            node_attr_i = None
            node_attr_j = None

        # Node i receives message from j -> i
        if node_attr_i is not None:
            agg_i = torch.cat(
                [h_i, edge_ji, node_attr_i],
                dim=1
            )
        else:
            agg_i = torch.cat(
                [h_i, edge_ji],
                dim=1
            )

        # Node j receives message from i -> j
        if node_attr_j is not None:
            agg_j = torch.cat(
                [h_j, edge_ij, node_attr_j],
                dim=1
            )
        else:
            agg_j = torch.cat(
                [h_j, edge_ij],
                dim=1
            )

        # ============================================================
        # Node MLP
        # ============================================================

        h_i_new = self.node_mlp(agg_i)
        h_j_new = self.node_mlp(agg_j)

        # Same recurrent update as E_GCL
        if self.recurrent:
            h_i_new = h_i + h_i_new
            h_j_new = h_j + h_j_new

        # ============================================================
        # Write updated nodes back
        # ============================================================

        h_updated = h.clone()

        h_updated[rows] = h_i_new
        h_updated[cols] = h_j_new

        return h_updated

###############################################################################
# Pairwise Joint Update Layer (suggestion #4)
###############################################################################

# !!!It is possible to use less NN calls for more speedup. Do not need message and update NNs, since no aggregation.!!!
# !!!Need to edit pairwise nn, it uses the same dimension for standard and pairwise.!!!

class SelectedPairEGNNResidual(PairwiseEGCL):
    """Standard E_GCL node residuals on one matching, without aggregation.

    Match E_GCL's receiver-first convention: edge_model(h_i,h_j) feeds node i.
    Both directions use the same pre-update states. No coordinates are updated.
    """
    def __init__(self, state_nf, mlp_nf, act_fn=nn.SiLU(), attention=False):
        super().__init__(state_nf, state_nf, mlp_nf, act_fn=act_fn,
                         recurrent=False, attention=attention)

    def forward(self, h_i, h_j, radial):
        left = torch.cat((h_i, h_j), dim=0)
        right = torch.cat((h_j, h_i), dim=0)
        messages = self.edge_model(left, right, torch.cat((radial, radial), dim=0))
        delta = self.node_mlp(torch.cat((left, messages), dim=-1))
        return delta.chunk(2, dim=0)


class PairwiseSymAsymLayer(nn.Module):
    """
    Both endpoints update simultaneously from the same pre-update state:
        h_s = h_i + h_j                    (symmetric)
        h_d = h_i - h_j                    (antisymmetric)
        z_s = f(h_s, |h_d|, radial)      (symmetric update)
        z_d = h_d * g(h_s, |h_d|, radial)  (antisymmetric, odd function)
        h_i_new = h_i + z_s + z_d
        h_j_new = h_j + z_s - z_d

    Swapping i <-> j gives identical equations (permutation equivariant).
    Nodes NOT in the matching pass through unchanged.
    """

    def __init__(self, hidden_nf, act_fn=nn.SiLU(), gate_activation='sigmoid', antisymmetric_basis='difference'):
        super(PairwiseSymAsymLayer, self).__init__()
        self.hidden_nf = hidden_nf
        if gate_activation not in ('sigmoid', 'identity') or antisymmetric_basis not in ('difference', 'sign'):
            raise ValueError('Invalid sym/asym gate activation or antisymmetric basis.')
        self.antisymmetric_basis = antisymmetric_basis

        # f_s: symmetric MLP. Input: h_s + |h_d| + radial = 2*hidden_nf + 1
        self.f_s = nn.Sequential(
            nn.Linear(2 * hidden_nf + 1, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
        )

        # The gate sees symmetric context. h_d or sign(h_d) makes z_d antisymmetric.
        self.f_d_gate = nn.Sequential(
            nn.Linear(2 * hidden_nf + 1, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            nn.Sigmoid() if gate_activation == 'sigmoid' else nn.Identity(),
        )

    def forward(self, h, x, rows, cols, edge_weights=None):
        """
        Args:
            h:    (total_nodes, hidden_nf) node embeddings
            x:    (total_nodes, 3) coordinates
            rows: (num_matched_edges,) source indices
            cols: (num_matched_edges,) target indices
        Returns:
            h_updated: (total_nodes, hidden_nf)
        """
        if rows.size(0) == 0:
            return h

        h_i = h[rows]
        h_j = h[cols]

        coord_diff = x[rows] - x[cols]
        radial = (coord_diff ** 2).sum(dim=-1, keepdim=True)

        h_s = h_i + h_j
        h_d = h_i - h_j

        z_s = self.f_s(torch.cat([h_s, h_d.abs(), radial], dim=-1))
        gate = self.f_d_gate(torch.cat([h_s, h_d.abs(), radial], dim=-1))
        z_d = (h_d.sign() if self.antisymmetric_basis == 'sign' else h_d) * gate

        if edge_weights is not None:
            if hasattr(self, 'egnn_update'):
                raise ValueError('Added EGNN branch requires one unweighted matching.')
            return weighted_pair_update(h, rows, cols, z_s + z_d, z_s - z_d, edge_weights)

        h_i_new = h_i + z_s + z_d
        h_j_new = h_j + z_s - z_d

        if hasattr(self, 'egnn_update'):
            delta_i, delta_j = self.egnn_update(h_i, h_j, radial)
            h_i_new = h_i_new + delta_i
            h_j_new = h_j_new + delta_j

        h_updated = h.clone()
        h_updated[rows] = h_i_new
        h_updated[cols] = h_j_new

        return h_updated


class PairwiseSymAsymBottleneckLayer(nn.Module):
    """Narrow update MLPs with a wide state; optional unrestricted/sign gate.

    The sign option changes only the antisymmetric multiplier, not the MLP
    inputs. torch.sign has zero derivative; gradients still flow through the
    context-dependent gate, symmetric branch, and residual state.
    """

    def __init__(
        self,
        hidden_nf,
        pairwise_nf,
        act_fn=nn.SiLU(),
        symmetric_uses_abs_diff=True,
        gate_uses_sum=True,
        gate_activation='sigmoid',
        antisymmetric_basis='difference',
    ):
        super().__init__()
        self.hidden_nf = hidden_nf
        if gate_activation not in ('sigmoid', 'identity') or antisymmetric_basis not in ('difference', 'sign'):
            raise ValueError('Invalid sym/asym gate activation or antisymmetric basis.')
        self.antisymmetric_basis = antisymmetric_basis
        symmetric_input_nf = hidden_nf + 1
        gate_input_nf = hidden_nf + 1
        if symmetric_uses_abs_diff:
            symmetric_input_nf += hidden_nf
        if gate_uses_sum:
            gate_input_nf += hidden_nf

        self.symmetric_uses_abs_diff = symmetric_uses_abs_diff
        self.gate_uses_sum = gate_uses_sum
        self.f_s = nn.Sequential(
            nn.Linear(symmetric_input_nf, pairwise_nf),
            act_fn,
            nn.Linear(pairwise_nf, hidden_nf),
        )
        self.f_d_gate = nn.Sequential(
            nn.Linear(gate_input_nf, pairwise_nf),
            act_fn,
            nn.Linear(pairwise_nf, hidden_nf),
            nn.Sigmoid() if gate_activation == 'sigmoid' else nn.Identity(),
        )

    def pair_updates(self, h_i, h_j, radial):
        h_s = h_i + h_j
        h_d = h_i - h_j
        h_d_abs = h_d.abs()

        symmetric_inputs = [h_s]
        if self.symmetric_uses_abs_diff:
            symmetric_inputs.append(h_d_abs)
        symmetric_inputs.append(radial)
        z_s = self.f_s(torch.cat(symmetric_inputs, dim=-1))

        gate = self.gate_values(h_s, h_d_abs, radial)
        z_d = (h_d.sign() if self.antisymmetric_basis == 'sign' else h_d) * gate
        return z_s, z_d

    def gate_values(self, h_s, h_d_abs, radial):
        """Return the learned signed/difference gate from symmetric context."""
        gate_inputs = []
        if self.gate_uses_sum:
            gate_inputs.append(h_s)
        gate_inputs.extend([h_d_abs, radial])
        return self.f_d_gate(torch.cat(gate_inputs, dim=-1))

    def forward(self, h, x, rows, cols, edge_weights=None):
        if rows.size(0) == 0:
            return h
        h_i, h_j = h[rows], h[cols]
        radial = (x[rows] - x[cols]).square().sum(dim=-1, keepdim=True)
        z_s, z_d = self.pair_updates(h_i, h_j, radial)

        if edge_weights is not None:
            if hasattr(self, 'egnn_update'):
                raise ValueError('Added EGNN branch requires one unweighted matching.')
            return weighted_pair_update(h, rows, cols, z_s + z_d, z_s - z_d, edge_weights)

        h_updated = h.clone()
        h_i_new = h_i + z_s + z_d
        h_j_new = h_j + z_s - z_d
        if hasattr(self, 'egnn_update'):
            delta_i, delta_j = self.egnn_update(h_i, h_j, radial)
            h_i_new = h_i_new + delta_i
            h_j_new = h_j_new + delta_j
        h_updated[rows] = h_i_new
        h_updated[cols] = h_j_new
        return h_updated


class PairwiseCenteredDifferenceBottleneckLayer(PairwiseSymAsymBottleneckLayer):
    """Selected-pair sym/asym update with a zero-centered difference scale.

    Its direct pair update is

    ``z_d = .5 * (k * tanh(q_ij) - 1) * (h_i - h_j)``.

    Since the endpoints of a selected frame form a disjoint matching, the
    inherited simultaneous endpoint update gives exactly
    ``d_ij^{t+1} = k * tanh(q_ij) * d_ij^t`` for every selected pair.  The
    symmetric message is retained and cancels from that difference.  ``k=2``
    admits contraction, amplification, and sign reversal.
    """
    def __init__(self, hidden_nf, pairwise_nf, act_fn=nn.SiLU(),
                 difference_scale=2.0, **kwargs):
        super().__init__(hidden_nf, pairwise_nf, act_fn=act_fn, **kwargs)
        self.f_d_gate[-1] = nn.Tanh()
        self.difference_scale = float(difference_scale)

    def pair_updates(self, h_i, h_j, radial):
        h_s = h_i + h_j
        h_d = h_i - h_j
        h_d_abs = h_d.abs()

        symmetric_inputs = [h_s]
        if self.symmetric_uses_abs_diff:
            symmetric_inputs.append(h_d_abs)
        symmetric_inputs.append(radial)
        z_s = self.f_s(torch.cat(symmetric_inputs, dim=-1))

        gate = self.gate_values(h_s, h_d_abs, radial)
        z_d = 0.5 * (self.difference_scale * gate - 1.0) * h_d
        return z_s, z_d


class PairwiseResidualTanhDifferenceBottleneckLayer(PairwiseSymAsymBottleneckLayer):
    """Selected-pair tanh interaction with an explicit residual multiplier.

    The two endpoints still receive the usual symmetric update.  The odd
    update is set to ``z_d = .5*k*tanh(q_ij)*(h_i-h_j)``, giving exactly

    ``d_ij^(t+1) = (1 + k*tanh(q_ij))*d_ij^t``.

    ``k`` is either the fixed scalar one or a scalar parameter initialized at
    one.  It is deliberately scalar (not a per-channel vector) so this is a
    minimal, interpretable change to the original pairwise interaction.
    """
    def __init__(self, hidden_nf, pairwise_nf, act_fn=nn.SiLU(),
                 learnable_k=False, initial_k=1.0, **kwargs):
        super().__init__(hidden_nf, pairwise_nf, act_fn=act_fn, **kwargs)
        self.f_d_gate[-1] = nn.Tanh()
        if learnable_k:
            self.k = nn.Parameter(torch.tensor(float(initial_k)))
        else:
            self.register_buffer('k', torch.tensor(float(initial_k)))
        self.learnable_k = bool(learnable_k)

    def pair_updates(self, h_i, h_j, radial):
        h_s = h_i + h_j
        h_d = h_i - h_j
        h_d_abs = h_d.abs()

        symmetric_inputs = [h_s]
        if self.symmetric_uses_abs_diff:
            symmetric_inputs.append(h_d_abs)
        symmetric_inputs.append(radial)
        z_s = self.f_s(torch.cat(symmetric_inputs, dim=-1))

        gate = self.gate_values(h_s, h_d_abs, radial)
        z_d = 0.5 * self.k * gate * h_d
        return z_s, z_d


class PairwiseMixedOddLayer(PairwiseSymAsymBottleneckLayer):
    """Bounded shared update and odd channel mixing, with a wide residual state."""
    symmetric_scale = 0.1
    antisymmetric_scale = 0.1

    def __init__(self, hidden_nf, pairwise_nf, act_fn=nn.SiLU(), **kwargs):
        if kwargs.get('gate_activation', 'sigmoid') != 'sigmoid' or kwargs.get('antisymmetric_basis', 'difference') != 'difference':
            raise ValueError('Mixed-odd defines its own tanh gate and difference basis.')
        super().__init__(hidden_nf, pairwise_nf, act_fn, **kwargs)
        self.f_d_gate = nn.Sequential(
            nn.Linear(2 * hidden_nf + 1, pairwise_nf), act_fn,
            nn.Linear(pairwise_nf, pairwise_nf), nn.Tanh())
        self.difference_in = nn.Linear(hidden_nf, pairwise_nf, bias=False)
        self.difference_out = nn.Linear(pairwise_nf, hidden_nf, bias=False)

    def pair_updates(self, h_i, h_j, radial):
        difference = h_i - h_j
        context = torch.cat(((h_i + h_j) * 0.5, difference.abs(), radial), dim=-1)
        z_s = self.symmetric_scale * torch.tanh(self.f_s(context))
        odd_hidden = torch.tanh(self.difference_in(difference))
        z_d = self.antisymmetric_scale * torch.tanh(
            self.difference_out(odd_hidden * self.f_d_gate(context)))
        return z_s, z_d


class PairwiseBoundedSignedLayer(PairwiseSymAsymBottleneckLayer):
    """Original symmetric update, with difference multiplier in [0.5, 1.5]."""
    antisymmetric_scale = 0.25

    def __init__(self, hidden_nf, pairwise_nf, act_fn=nn.SiLU(), **kwargs):
        if kwargs.get('gate_activation', 'sigmoid') != 'sigmoid' or kwargs.get('antisymmetric_basis', 'difference') != 'difference':
            raise ValueError('Bounded-signed defines its own tanh gate and difference basis.')
        super().__init__(hidden_nf, pairwise_nf, act_fn, **kwargs)
        self.f_d_gate[-1] = nn.Tanh()

    def pair_updates(self, h_i, h_j, radial):
        z_s, z_d = super().pair_updates(h_i, h_j, radial)
        return z_s, self.antisymmetric_scale * z_d


###############################################################################
# HybridEGNN (n_standard_layers standard EGNN + n_pairwise_layers pairwise)
###############################################################################
class HybridEGNN(nn.Module):
    """
    Hybrid model:
      - first `n_standard_layers` use standard EGNN message passing
      - next `n_pairwise_layers` use pairwise updates on scheduled sparse edges
      - `sym_asym_bottleneck` and `sym_asym_split` keep the standard hidden width
        through pairwise updates while using `pairwise_nf` as their MLP width

    `sparse_edges_per_layer` must be a list of length `n_standard_layers +
    n_pairwise_layers` (i.e. one entry per total layer).  The first
    `n_standard_layers` entries are ignored by the forward pass (standard layers
    use the dense `edges` / `edge_mask` arguments instead); the remaining
    `n_pairwise_layers` entries are consumed by the pairwise layers in order.

    Callers should build the schedule with:
        n_layers = n_standard_layers + n_pairwise_layers
    so that `assemble_batch_sparse_edges` returns a list of the right length.

    Omitting `frame_selection` (or setting it to 'fixed') uses the previous
    deterministic schedule and creates no learnable frame selectors.
    With `frame_selection='learned_gumbel'`, supply `frame_candidates` instead
    of a fixed schedule. During training, each layer samples one frame per
    molecule using hard Gumbel-softmax; at evaluation it picks the highest-
    probability frame. The straight-through gradient uses the relaxed softmax.
    During training, candidate updates are evaluated together for this gradient,
    but only the sampled frame contributes to the forward result. Evaluation
    computes updates only for the chosen frame. The graph state remains wide
    for bottleneck variants; the external projection changes width once.
    """

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, pairwise_nf, device='cpu',
                 act_fn=nn.SiLU(), n_standard_layers=5, n_pairwise_layers=3,
                 coords_weight=1.0, attention=False, node_attr=1,
                 pairwise_layer_type='sym_asym', frame_selection='fixed',
                 selector_hidden_nf=16, frame_temperature=1.0, pairwise_egnn_update=False,
                 pairwise_gate_activation='sigmoid', pairwise_antisymmetric_basis='difference',
                 fast_path=False):
        super(HybridEGNN, self).__init__()

        self.hidden_nf = hidden_nf
        self.pairwise_nf = pairwise_nf
        # This execution option adds no parameters or buffers. Existing
        # checkpoints load unchanged and legacy execution remains the default.
        self.fast_path = bool(fast_path)
        self.pairwise_layer_type = pairwise_layer_type
        self.pairwise_egnn_update = pairwise_egnn_update
        if pairwise_layer_type == 'egcl' and (pairwise_gate_activation != 'sigmoid' or pairwise_antisymmetric_basis != 'difference'):
            raise ValueError('Gate/basis options require a sym/asym layer.')
        if pairwise_egnn_update and (frame_selection not in ('fixed', 'learned_gumbel_single')
                                     or pairwise_layer_type == 'egcl' or node_attr or in_edge_nf):
            raise ValueError('Added pairwise EGNN requires a fixed/single matching, sym/asym layer, node_attr=0 and in_edge_nf=0.')
        if frame_selection not in {'fixed', 'learned_gumbel', 'learned_gumbel_single', 'legacy_soft_mixture'}:
            raise ValueError('Unknown frame_selection mode: ' + frame_selection)
        if frame_selection != 'fixed' and pairwise_layer_type == 'egcl':
            raise ValueError('learned_gumbel requires a symmetric/asymmetric pairwise layer.')
        self.frame_selection = frame_selection
        self.last_frame_weights = ()
        self.last_frame_probabilities = ()
        self.device = device
        self.n_standard_layers = n_standard_layers
        self.n_pairwise_layers = n_pairwise_layers
        self.n_layers = n_standard_layers + n_pairwise_layers
        self.node_attr = node_attr

        self.register_buffer("mass_table", _build_mass_table())

        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        n_node_attr = in_node_nf if node_attr else 0

        # Standard EGNN layers first
        for i in range(n_standard_layers):
            self.add_module(
                f"gcl_{i}",
                E_GCL_mask(
                    hidden_nf, hidden_nf, hidden_nf,
                    edges_in_d=in_edge_nf,
                    nodes_attr_dim=n_node_attr,
                    act_fn=act_fn,
                    recurrent=True,
                    coords_weight=coords_weight,
                    attention=attention,
                )
            )

        internal_width_pairwise_types = {
            'sym_asym_bottleneck',
            'sym_asym_split',
            'sym_asym_mixed_odd',
            'sym_asym_bounded_signed',
        }
        uses_internal_width = pairwise_layer_type in internal_width_pairwise_types

        if uses_internal_width or hidden_nf == pairwise_nf:
            self.hidden_to_pairwise = nn.Identity()
        else:
            self.hidden_to_pairwise = nn.Linear(hidden_nf, pairwise_nf)

        # Select pairwise layer architecture. The bottleneck variants keep the
        # residual stream at hidden_nf and use pairwise_nf inside their MLPs.
        pairwise_layer_types = {
            'sym_asym': PairwiseSymAsymLayer,
            'sym_asym_bottleneck': PairwiseSymAsymBottleneckLayer,
            'sym_asym_split': PairwiseSymAsymBottleneckLayer,
            'sym_asym_mixed_odd': PairwiseMixedOddLayer,
            'sym_asym_bounded_signed': PairwiseBoundedSignedLayer,
            'egcl': PairwiseEGCL,
        }

        if pairwise_layer_type not in pairwise_layer_types:
            raise ValueError(
            f"Unknown pairwise_layer_type: {pairwise_layer_type}. "
            f"Choose from {list(pairwise_layer_types.keys())}.")

        pairwise_layer_class = pairwise_layer_types[pairwise_layer_type]

        # Pairwise layers after
        for i in range(n_pairwise_layers):

            if pairwise_layer_type == 'egcl':
                pairwise_layer = pairwise_layer_class(
                input_nf=pairwise_nf,
                output_nf=pairwise_nf,
                hidden_nf=pairwise_nf,
                edges_in_d=in_edge_nf,
                nodes_attr_dim=n_node_attr,
                act_fn=act_fn,
                recurrent=True,
                attention=attention
            )

            elif pairwise_layer_type in internal_width_pairwise_types:
                pairwise_layer = pairwise_layer_class(
                    hidden_nf,
                    pairwise_nf,
                    act_fn,
                    symmetric_uses_abs_diff=pairwise_layer_type != 'sym_asym_split',
                    gate_uses_sum=pairwise_layer_type != 'sym_asym_split',
                    gate_activation=pairwise_gate_activation,
                    antisymmetric_basis=pairwise_antisymmetric_basis,
                )
            else:
                pairwise_layer = pairwise_layer_class(
                    pairwise_nf, act_fn,
                    gate_activation=pairwise_gate_activation,
                    antisymmetric_basis=pairwise_antisymmetric_basis)

            self.add_module(
                f"pairwise_{i}",
                pairwise_layer
                )
            if frame_selection != 'fixed':
                self.add_module(f'frame_selector_{i}', FrameSelector(
                    hidden_nf if uses_internal_width else pairwise_nf,
                    selector_hidden_nf, frame_temperature))

        readout_nf = hidden_nf if uses_internal_width else pairwise_nf
        self.readout_nf = readout_nf
        self.node_dec = nn.Sequential(
            nn.Linear(readout_nf, readout_nf),
            act_fn,
            nn.Linear(readout_nf, readout_nf),
        )
        self.graph_dec = nn.Sequential(
            nn.Linear(readout_nf, readout_nf),
            act_fn,
            nn.Linear(readout_nf, 1),
        )

        # Initialize extra branches last: common parameters are bitwise equal
        # for the same seed with the option off/on.
        if pairwise_egnn_update:
            for i in range(n_pairwise_layers):
                self._modules[f'pairwise_{i}'].egnn_update = SelectedPairEGNNResidual(
                    readout_nf, pairwise_nf, act_fn=act_fn, attention=attention)

        self.to(self.device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes,
                charges=None, sparse_edges_per_layer=None, frame_candidates=None):

        if self.n_pairwise_layers > 0 and self.frame_selection != 'fixed':
            if frame_candidates is None:
                raise ValueError('Learned frame selection requires frame_candidates.')
        elif self.n_pairwise_layers > 0:
            if sparse_edges_per_layer is None:
                raise ValueError("HybridEGNN requires sparse_edges_per_layer for pairwise layers.")

            # FIX: sparse_edges_per_layer must cover ALL layers (standard + pairwise)
            # so that pairwise layer i reads from index n_standard_layers + i.
            if len(sparse_edges_per_layer) != self.n_layers:
                raise ValueError(
                    f"sparse_edges_per_layer must have exactly {self.n_layers} entries "
                    f"(n_standard_layers={self.n_standard_layers} + "
                    f"n_pairwise_layers={self.n_pairwise_layers}), "
                    f"got {len(sparse_edges_per_layer)}."
                )

        h = self.embedding(h0)

        # Coordinates stay fixed throughout this model. The caller may supply
        # only nonzero-mask edges through the existing edge arguments, avoiding
        # padded/self-edge work without any GPU boolean-index synchronization.
        standard_radial = None
        if self.fast_path and self.n_standard_layers:
            rows, cols = edges
            standard_radial = (x[rows] - x[cols]).square().sum(dim=-1, keepdim=True)
        if self.fast_path and frame_candidates is not None and 'padded_rows' in frame_candidates:
            # Cache geometry only for this forward, retaining coordinate
            # gradients and avoiding stale autograd graphs in the batch cache.
            frame_candidates = dict(frame_candidates)
            frame_rows, frame_cols = frame_candidates['padded_rows'], frame_candidates['padded_cols']
            frame_candidates['padded_radial'] = (
                x[frame_rows] - x[frame_cols]).square().sum(dim=-1, keepdim=True)

        # Full standard EGNN layers (use dense edges; sparse entries are ignored)
        for i in range(self.n_standard_layers):
            if self.node_attr:
                h, _, _ = self._modules[f"gcl_{i}"](
                    h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=h0, n_nodes=n_nodes,
                    radial=standard_radial, fast_path=self.fast_path
                )
            else:
                h, _, _ = self._modules[f"gcl_{i}"](
                    h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=None, n_nodes=n_nodes,
                    radial=standard_radial, fast_path=self.fast_path
                )

        h = self.hidden_to_pairwise(h)

        # FIX: index pairwise entries starting at n_standard_layers, not 0
        # Pairwise layers
        frame_weights = []
        frame_probabilities = []
        for i in range(self.n_pairwise_layers):
            if getattr(self, 'dense_pairwise_message_passing', False):
                h = self._modules[f'pairwise_{i}'](h, x, node_mask, n_nodes)
                continue
            if self.frame_selection != 'fixed':
                original_h = h
                if getattr(self, 'gradient_isolated', False):
                    h = h.detach()
                selector = self._modules[f'frame_selector_{i}']
                hard_selection = self.frame_selection in ('learned_gumbel', 'learned_gumbel_single')
                weights = selector(h, x, frame_candidates, hard=hard_selection)
                if self.frame_selection == 'learned_gumbel_single':
                    h = single_frame_pair_update(
                        self._modules[f'pairwise_{i}'], h, x, frame_candidates, weights)
                else:
                    edge_weights = weights.reshape(-1)[frame_candidates['frame_index']]
                    if hard_selection and not self.training:
                        selected_edges = edge_weights > 0.5
                        h = self._modules[f'pairwise_{i}'](
                            h, x, frame_candidates['rows'][selected_edges],
                            frame_candidates['cols'][selected_edges])
                    else:
                        h = self._modules[f'pairwise_{i}'](
                            h, x, frame_candidates['rows'], frame_candidates['cols'],
                            edge_weights=edge_weights)
                if getattr(self, 'gradient_isolated', False):
                    h = original_h + (h - original_h.detach())
                frame_weights.append(weights.detach())
                frame_probabilities.append(selector.last_probabilities)
                continue

            sparse_rows, sparse_cols, _ = sparse_edges_per_layer[
            self.n_standard_layers + i
            ]

            if self.pairwise_layer_type == 'egcl':

                if self.node_attr:
                    h = self._modules[f"pairwise_{i}"](
                    h,
                    x,
                    sparse_rows,
                    sparse_cols,
                    node_attr=h0)
                    
                else:
                    h = self._modules[f"pairwise_{i}"](
                    h,
                    x,
                    sparse_rows,
                    sparse_cols,
                    node_attr=None)

            else:
                h = self._modules[f"pairwise_{i}"](
                h,
                x,
                sparse_rows,
                sparse_cols)

        self.last_frame_weights = tuple(frame_weights)
        self.last_frame_probabilities = tuple(frame_probabilities)
        h = self.node_dec(h)
        # node_mask must be (total_nodes, 1) to broadcast correctly over hidden_nf
        h = h * node_mask
        h = h.view(-1, n_nodes, self.readout_nf)
        h = torch.sum(h, dim=1)
        pred = self.graph_dec(h)
        return pred.squeeze(1)

###############################################################################
# Edge coloring utilities
###############################################################################

_ATOMIC_MASS: Dict[int, float] = {
    1: 1.008, 2: 4.003, 3: 6.941, 4: 9.012, 5: 10.811,
    6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998, 10: 20.180,
    11: 22.990, 12: 24.305, 13: 26.982, 14: 28.086, 15: 30.974,
    16: 32.065, 17: 35.453, 18: 39.948, 19: 39.098, 20: 40.078,
    35: 79.904, 53: 126.904,
}
_MAX_Z = 100


def _build_mass_table(max_z: int = _MAX_Z) -> torch.Tensor:
    table = torch.zeros(max_z + 1, dtype=torch.float32)
    for z, m in _ATOMIC_MASS.items():
        if z <= max_z:
            table[z] = m
    for z in range(max_z + 1):
        if table[z] == 0:
            table[z] = float(z)
    return table


def _unique_undirected_pairs(edge_index):
    """Extract unique undirected edges from directed edge_index."""
    rows, cols = edge_index
    e_count = rows.size(0)
    pair_map: Dict[Tuple[int, int], int] = {}
    pairs: List[Tuple[int, int]] = []
    edge_to_pair = torch.empty(e_count, dtype=torch.long)
    for e in range(e_count):
        a, b = int(rows[e]), int(cols[e])
        u, v = (a, b) if a < b else (b, a)
        key = (u, v)
        idx = pair_map.get(key)
        if idx is None:
            idx = len(pairs); pair_map[key] = idx; pairs.append(key)
        edge_to_pair[e] = idx
    return pairs, edge_to_pair


###############################################################################
# Suggestion #1:(Vizing's theorem)
###############################################################################

def _vizing_heuristic_coloring(pairs):
    """
    Improved edge coloring heuristic using networkx line graph + vertex coloring.
    At most D+1 colors used (Vizing's bound) where D is max degree.
    Falls back to greedy if networkx is unavailable.
    """
    try:
        import networkx as nx
        from networkx.algorithms.coloring import greedy_color

        # Build line graph: each undirected edge becomes a node,
        # two nodes are connected if the original edges share an endpoint
        G = nx.Graph()
        for p_idx, (u, v) in enumerate(pairs):
            G.add_edge(u, v, pair_idx=p_idx)

        # Edge coloring = vertex coloring of line graph
        L = nx.line_graph(G)

        # Map line graph nodes back to pair indices
        # Line graph nodes are (u,v) tuples from G's edges
        node_to_pair = {}
        for u, v, data in G.edges(data=True):
            edge_key = (min(u,v), max(u,v))
            node_to_pair[edge_key] = data['pair_idx']
            # Line graph uses frozenset or tuple as node names
            node_to_pair[(u,v)] = data['pair_idx']
            node_to_pair[(v,u)] = data['pair_idx']

        coloring = greedy_color(L, strategy='largest_first')

        colors = [-1] * len(pairs)
        for lg_node, color in coloring.items():
            # lg_node is a frozenset or tuple representing an edge in G
            if isinstance(lg_node, frozenset):
                u, v = sorted(lg_node)
            else:
                u, v = lg_node
            key = (min(u,v), max(u,v))
            if key in node_to_pair:
                colors[node_to_pair[key]] = color

        # Verify all colored
        if -1 in colors:
            # Fallback
            return _greedy_pair_coloring(pairs)
        return colors

    except (ImportError, Exception):
        return _greedy_pair_coloring(pairs)


def _greedy_pair_coloring(pairs):
    """Original greedy coloring as fallback."""
    colors = [-1] * len(pairs)
    node_to_pairs: Dict[int, List[int]] = {}
    for p_idx, (u, v) in enumerate(pairs):
        node_to_pairs.setdefault(u, []).append(p_idx)
        node_to_pairs.setdefault(v, []).append(p_idx)
    for p_idx, (u, v) in enumerate(pairs):
        used = {colors[n] for n in node_to_pairs[u] + node_to_pairs[v] if colors[n] != -1}
        c = 0
        while c in used:
            c += 1
        colors[p_idx] = c
    return colors


def _color_masks_single(edge_index):
    """Return Vizing edge-color masks over directed edges."""
    pairs, edge_to_pair = _unique_undirected_pairs(edge_index)
    if len(pairs) == 0:
        return []
    pair_colors = _vizing_heuristic_coloring(pairs)
    num_colors = max(pair_colors) + 1
    pair_colors_t = torch.tensor(pair_colors, dtype=torch.long)
    edge_colors = pair_colors_t[edge_to_pair]
    return [(edge_colors == c) for c in range(num_colors)]


###############################################################################
# Suggestion #2: mass_product scoring 
###############################################################################

def _score_color_classes(color_masks, edge_index, masses, positions, distance_power=1):
    """Score each color by mean m_i*m_j / max(distance, 1e-8)**power."""
    if distance_power not in (1, 2):
        raise ValueError('distance_power must be 1 or 2')
    rows, cols = edge_index
    scores = []
    for mask in color_masks:
        m = mask.bool()
        if m.sum().item() == 0:
            scores.append(float("-inf"))
            continue
        distances = torch.norm(positions[rows[m]] - positions[cols[m]], dim=-1)
        denominator = distances.clamp_min(1e-8).pow(distance_power)
        pair_scores = masses[rows[m]] * masses[cols[m]] / denominator
        scores.append(pair_scores.mean().item())
    return scores

def build_frame_schedule_single(
    edge_index,
    charges,
    positions,
    n_layers,
    mass_table,
    color_masks=None,
    distance_power=1,
):
    """Select top K Vizing colors by mean mass-product/distance**power, ascending."""
    z = charges.long().clamp(0, mass_table.size(0) - 1)
    masses = mass_table.to(z.device)[z]
    if color_masks is None:
        color_masks = _color_masks_single(edge_index)

    if not color_masks:
        raise ValueError("No edges found — cannot build frame schedule.")

    scores = _score_color_classes(color_masks, edge_index, masses, positions, distance_power)
    selected = sorted(range(len(scores)), key=lambda c: (-scores[c], c))[:n_layers]
    ordered = sorted(selected, key=lambda c: (scores[c], c))
    if not ordered:
        raise ValueError("At least one pairwise layer is required to build a frame schedule.")
    schedule = ordered + [ordered[-1]] * (n_layers - len(ordered))
    return color_masks, schedule


###############################################################################
# Precompute + Assembly
###############################################################################

def precompute_molecule_colorings(
    dataloaders: Dict,
    n_layers: int,
    active_layer_start: int = 0,
    distance_power: int = 1,
) -> Dict[tuple, Dict[str, List[torch.Tensor]]]:
    """
    Precompute the fixed Vizing/top-K schedule for each unique molecule geometry.

    For HybridEGNN, pass n_layers = n_standard_layers + n_pairwise_layers so
    that the returned cache entries have one schedule slot per total layer.
    The standard-layer slots will simply be unused at inference time.
    active_layer_start marks the first pairwise layer; preceding dense-layer
    slots are left empty.
    distance_power selects inverse distance (1) or inverse squared distance (2).
    The schedule cache is local to this call and therefore to this scoring choice.
    """
    if distance_power not in (1, 2):
        raise ValueError('distance_power must be 1 or 2')
    mass_table = _build_mass_table()
    cache: Dict[tuple, Dict[str, List[torch.Tensor]]] = {}
    if not 0 <= active_layer_start <= n_layers:
        raise ValueError('active_layer_start must be between zero and n_layers')
    start = active_layer_start
    # Every input here is a complete graph with the same row-major edge order.
    # Its coloring depends on n_real and the fixed coloring algorithm only,
    # not on charges or coordinates. Keep templates local to this invocation.
    topology_templates = {}
    started = last_report = time.perf_counter()
    visited = 0

    for split, loader in dataloaders.items():
        print(f'Preparing {split} coloring schedules...', flush=True)
        for data in loader:
            batch_size, n_nodes, _ = data['positions'].size()
            charges_batch = data['charges']
            atom_mask_batch = data['atom_mask']

            for g in range(batch_size):
                visited += 1
                n_real = int(atom_mask_batch[g].sum().item())
                if n_real < 2:
                    continue

                charges_g = charges_batch[g, :n_real].long().view(-1)
                positions_g = data['positions'][g, :n_real]
                cache_key = _molecule_cache_key(charges_g, positions_g)
                if cache_key in cache:
                    continue

                if n_real not in topology_templates:
                    idx_i = torch.arange(n_real).unsqueeze(1).expand(n_real, n_real).reshape(-1)
                    idx_j = torch.arange(n_real).unsqueeze(0).expand(n_real, n_real).reshape(-1)
                    no_self = idx_i != idx_j
                    local_rows_t = idx_i[no_self]
                    local_cols_t = idx_j[no_self]
                    masks = _color_masks_single((local_rows_t, local_cols_t))
                    topology_templates[n_real] = (local_rows_t, local_cols_t, masks)
                local_rows_t, local_cols_t, template_masks = topology_templates[n_real]

                color_masks, schedule = build_frame_schedule_single(
                    edge_index=(local_rows_t, local_cols_t),
                    charges=charges_g,
                    positions=positions_g,
                    n_layers=n_layers - start,
                    mass_table=mass_table,
                    color_masks=template_masks,
                    distance_power=distance_power,
                )

                layer_rows, layer_cols, layer_counts = [], [], []
                for layer_idx in range(n_layers):
                    if layer_idx < start:
                        layer_rows.append(torch.empty(0, dtype=torch.long))
                        layer_cols.append(torch.empty(0, dtype=torch.long))
                        layer_counts.append(0)
                        continue
                    color_idx = schedule[layer_idx - start]
                    mask = color_masks[color_idx]
                    active_rows = local_rows_t[mask].contiguous()
                    active_cols = local_cols_t[mask].contiguous()
                    layer_rows.append(active_rows)
                    layer_cols.append(active_cols)
                    layer_counts.append(int(active_rows.numel()))

                cache[cache_key] = {
                    "rows": layer_rows,
                    "cols": layer_cols,
                    "counts": layer_counts,
                }
            now = time.perf_counter()
            if now - last_report >= 10:
                print(f'Coloring schedules: {visited:,} molecules scanned, '
                      f'{len(cache):,} unique schedules, '
                      f'{len(topology_templates)} topology templates; '
                      f'{now - started:.1f}s elapsed', flush=True)
                last_report = now

    print(f'Precomputed colorings for {len(cache):,} unique molecules using '
          f'{len(topology_templates)} topology templates in '
          f'{time.perf_counter() - started:.1f}s', flush=True)
    return cache


def assemble_batch_sparse_edges(
    coloring_cache, charges_batch, atom_mask_batch,
    n_nodes, n_layers, device, positions_batch,
):
    if positions_batch is None:
        raise ValueError("positions_batch is required for geometry-ranked coloring schedules.")
    if charges_batch.dim() == 3 and charges_batch.size(-1) == 1:
        charges_batch = charges_batch.squeeze(-1)
    batch_size = charges_batch.size(0)

    groups: Dict[tuple, List[int]] = {}
    for g in range(batch_size):
        n_real = int(atom_mask_batch[g].sum().item())
        if n_real < 2:
            continue
        charges_g = charges_batch[g, :n_real].long().view(-1)
        positions_g = positions_batch[g, :n_real]
        cache_key = _molecule_cache_key(charges_g, positions_g)
        if cache_key not in coloring_cache:
            raise RuntimeError(
                "Coloring schedule cache miss for the current molecule geometry."
            )
        groups.setdefault(cache_key, []).append(g)

    per_layer_rows_cpu = [[] for _ in range(n_layers)]
    per_layer_cols_cpu = [[] for _ in range(n_layers)]

    for cache_key, graph_ids in groups.items():
        cached = coloring_cache[cache_key]
        offsets = torch.tensor(graph_ids, dtype=torch.long) * n_nodes
        for layer_idx in range(n_layers):
            base_rows = cached["rows"][layer_idx]
            base_cols = cached["cols"][layer_idx]
            if base_rows.numel() == 0:
                continue
            rows = (base_rows.unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1)
            cols = (base_cols.unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1)
            per_layer_rows_cpu[layer_idx].append(rows)
            per_layer_cols_cpu[layer_idx].append(cols)

    sparse_edges = []
    for layer_idx in range(n_layers):
        if per_layer_rows_cpu[layer_idx]:
            rows = torch.cat(per_layer_rows_cpu[layer_idx], dim=0).to(device, non_blocking=True)
            cols = torch.cat(per_layer_cols_cpu[layer_idx], dim=0).to(device, non_blocking=True)
        else:
            rows = torch.zeros(0, dtype=torch.long, device=device)
            cols = torch.zeros(0, dtype=torch.long, device=device)
        edge_mask = torch.ones(rows.size(0), 1, dtype=torch.float32, device=device)
        sparse_edges.append((rows, cols, edge_mask))
    return sparse_edges



def _molecule_cache_key(charges: torch.Tensor, positions: torch.Tensor) -> str:
    """Return a stable key for one molecular graph and its 3-D geometry."""
    charges_cpu = charges.detach().to(device="cpu", dtype=torch.int64).contiguous()
    positions_cpu = positions.detach().to(device="cpu", dtype=torch.float32).contiguous()

    digest = hashlib.sha256()
    digest.update(np.asarray(charges_cpu.numpy(), dtype=np.int64).tobytes())
    digest.update(np.asarray(positions_cpu.numpy(), dtype=np.float32).tobytes())
    digest.update(str(tuple(positions_cpu.shape)).encode("ascii"))
    return digest.hexdigest()
