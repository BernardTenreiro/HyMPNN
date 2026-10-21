from models.gcl import E_GCL, unsorted_segment_sum
import torch
from torch import nn
from typing import Dict, List, Tuple
import hashlib
import time

import numpy as np


class E_GCL_mask(E_GCL):
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0, nodes_attr_dim=0,
                 act_fn=nn.ReLU(), recurrent=True, coords_weight=1.0, attention=False):
        E_GCL.__init__(self, input_nf, output_nf, hidden_nf, edges_in_d=edges_in_d,
                        nodes_att_dim=nodes_attr_dim, act_fn=act_fn, recurrent=recurrent,
                        coords_weight=coords_weight, attention=attention)
        del self.coord_mlp
        self.act_fn = act_fn

    def forward(self, h, edge_index, coord, node_mask, edge_mask,
                edge_attr=None, node_attr=None, n_nodes=None):
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)
        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr)
        edge_feat = edge_feat * edge_mask
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)
        return h, coord, edge_attr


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

    def __init__(self, hidden_nf, act_fn=nn.SiLU()):
        super(PairwiseSymAsymLayer, self).__init__()
        self.hidden_nf = hidden_nf

        # f_s: symmetric MLP. Input: h_s + |h_d| + radial = 2*hidden_nf + 1
        self.f_s = nn.Sequential(
            nn.Linear(2 * hidden_nf + 1, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
        )

        # f_d gate sees symmetric pair context; multiplying by h_d makes z_d antisymmetric.
        self.f_d_gate = nn.Sequential(
            nn.Linear(2 * hidden_nf + 1, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            nn.Sigmoid(),
        )

    def forward(self, h, x, rows, cols):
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
        z_d = h_d * gate

        h_i_new = h_i + z_s + z_d
        h_j_new = h_j + z_s - z_d

        h_updated = h.clone()
        h_updated[rows] = h_i_new
        h_updated[cols] = h_j_new

        return h_updated


class PairwiseSymAsymBottleneckLayer(nn.Module):
    """Symmetric/asymmetric update with narrow MLPs and a wide residual state."""

    def __init__(
        self,
        hidden_nf,
        pairwise_nf,
        act_fn=nn.SiLU(),
        symmetric_uses_abs_diff=True,
        gate_uses_sum=True,
    ):
        super().__init__()
        self.hidden_nf = hidden_nf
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
            nn.Sigmoid(),
        )

    def forward(self, h, x, rows, cols):
        if rows.size(0) == 0:
            return h

        h_i = h[rows]
        h_j = h[cols]
        radial = (x[rows] - x[cols]).square().sum(dim=-1, keepdim=True)
        h_s = h_i + h_j
        h_d = h_i - h_j
        h_d_abs = h_d.abs()

        symmetric_inputs = [h_s]
        if self.symmetric_uses_abs_diff:
            symmetric_inputs.append(h_d_abs)
        symmetric_inputs.append(radial)
        z_s = self.f_s(torch.cat(symmetric_inputs, dim=-1))

        gate_inputs = []
        if self.gate_uses_sum:
            gate_inputs.append(h_s)
        gate_inputs.extend([h_d_abs, radial])
        gate = self.f_d_gate(torch.cat(gate_inputs, dim=-1))
        z_d = h_d * gate

        h_updated = h.clone()
        h_updated[rows] = h_i + z_s + z_d
        h_updated[cols] = h_j + z_s - z_d
        return h_updated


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
    """

    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, pairwise_nf, device='cpu',
                 act_fn=nn.SiLU(), n_standard_layers=5, n_pairwise_layers=3,
                 coords_weight=1.0, attention=False, node_attr=1,
                 pairwise_layer_type='sym_asym'):
        super(HybridEGNN, self).__init__()

        self.hidden_nf = hidden_nf
        self.pairwise_nf = pairwise_nf
        self.pairwise_layer_type = pairwise_layer_type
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
                )
            else:
                pairwise_layer = pairwise_layer_class(
                pairwise_nf,
                act_fn
                )

            self.add_module(
                f"pairwise_{i}",
                pairwise_layer
                )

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

        self.to(self.device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes,
                charges=None, sparse_edges_per_layer=None):

        if self.n_pairwise_layers > 0:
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

        # Full standard EGNN layers (use dense edges; sparse entries are ignored)
        for i in range(self.n_standard_layers):
            if self.node_attr:
                h, _, _ = self._modules[f"gcl_{i}"](
                    h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=h0, n_nodes=n_nodes
                )
            else:
                h, _, _ = self._modules[f"gcl_{i}"](
                    h, edges, x, node_mask, edge_mask,
                    edge_attr=edge_attr, node_attr=None, n_nodes=n_nodes
                )

        h = self.hidden_to_pairwise(h)

        # FIX: index pairwise entries starting at n_standard_layers, not 0
        # Pairwise layers
        for i in range(self.n_pairwise_layers):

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

def _score_color_classes(color_masks, edge_index, masses, positions):
    """Score each color by the mean endpoint-mass product divided by distance."""
    rows, cols = edge_index
    scores = []
    for mask in color_masks:
        m = mask.bool()
        if m.sum().item() == 0:
            scores.append(float("-inf"))
            continue
        distances = torch.norm(positions[rows[m]] - positions[cols[m]], dim=-1)
        pair_scores = masses[rows[m]] * masses[cols[m]] / distances.clamp_min(1e-8)
        scores.append(pair_scores.mean().item())
    return scores

def build_frame_schedule_single(
    edge_index,
    charges,
    positions,
    n_layers,
    mass_table,
    color_masks=None,
):
    """Vizing-color edges, select top K by mean mass-product/distance, order ascending."""
    z = charges.long().clamp(0, mass_table.size(0) - 1)
    masses = mass_table.to(z.device)[z]
    if color_masks is None:
        color_masks = _color_masks_single(edge_index)

    if not color_masks:
        raise ValueError("No edges found — cannot build frame schedule.")

    scores = _score_color_classes(color_masks, edge_index, masses, positions)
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
) -> Dict[tuple, Dict[str, List[torch.Tensor]]]:
    """
    Precompute the fixed Vizing/top-K schedule for each unique molecule geometry.

    For HybridEGNN, pass n_layers = n_standard_layers + n_pairwise_layers so
    that the returned cache entries have one schedule slot per total layer.
    The standard-layer slots will simply be unused at inference time.
    active_layer_start marks the first pairwise layer; preceding dense-layer
    slots are left empty.
    """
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
