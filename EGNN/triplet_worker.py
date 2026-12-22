"""One matched-seed Hybrid(7,1) condition; launched by triplet_experiments.py."""
import argparse
import json
import math
import os
import signal
from pathlib import Path

import psutil
import torch
from torch import nn

from pairwise_mechanism_study import Study, save_pt
from qm9.frame_candidates import FramePrecomputePaused
from qm9.models_pairwise import (
    E_GCL_mask_signed_push,
    HybridEGNN,
    SelectedPairEGNNResidual,
    PairwiseCenteredDifferenceBottleneckLayer,
    PairwiseResidualTanhDifferenceBottleneckLayer,
    PairwiseSymAsymBottleneckLayer,
)
from qm9.training_runtime import atomic_json


class PairwiseDualScale(PairwiseSymAsymBottleneckLayer):
    """Learned multiplicative updates for both pair sum and difference."""
    def __init__(self, hidden_nf=128, pairwise_nf=64):
        super().__init__(hidden_nf, pairwise_nf)
        self.f_d_gate[-1] = nn.Tanh()
        self.k_s = nn.Parameter(torch.tensor(1.0))
        self.k_d = nn.Parameter(torch.tensor(1.0))

    def pair_updates(self, h_i, h_j, radial):
        s, d = h_i+h_j, h_i-h_j
        context = torch.cat([s, d.abs(), radial], dim=-1)
        z_s = .5*self.k_s*torch.tanh(self.f_s(context))*s
        z_d = .5*self.k_d*self.f_d_gate(context)*d
        return z_s, z_d


class PairwiseOddInteraction(PairwiseSymAsymBottleneckLayer):
    """Selected-pair update with an exactly antisymmetric odd branch."""
    def __init__(self, hidden_nf, pairwise_nf, kind):
        super().__init__(hidden_nf, pairwise_nf)
        del self.f_d_gate
        self.kind = kind
        if kind == 'ordered':
            self.ordered = nn.Sequential(nn.Linear(2*hidden_nf+1, pairwise_nf),
                                         nn.SiLU(), nn.Linear(pairwise_nf, hidden_nf))
        elif kind == 'odd':
            self.odd_in = nn.Linear(hidden_nf, pairwise_nf, bias=False)
            self.odd_out = nn.Linear(pairwise_nf, hidden_nf, bias=False)
            self.context_gate = nn.Sequential(nn.Linear(2*hidden_nf+1, pairwise_nf),
                                              nn.SiLU(), nn.Linear(pairwise_nf, pairwise_nf), nn.Sigmoid())
        else:
            raise ValueError(kind)

    def pair_updates(self, h_i, h_j, radial):
        d = h_i-h_j
        context = torch.cat([h_i+h_j, d.abs(), radial], dim=-1)
        z_s = self.f_s(context)
        if self.kind == 'ordered':
            ij = self.ordered(torch.cat([h_i,h_j,radial], dim=-1))
            ji = self.ordered(torch.cat([h_j,h_i,radial], dim=-1))
            z_d = .5*(ij-ji)
        else:
            z_d = self.odd_out(self.context_gate(context)*torch.tanh(self.odd_in(d)))
        return z_s, z_d


class PairwiseSymmetricVariants(PairwiseSymAsymBottleneckLayer):
    """Four selected-matching pair updates, equivariant under pair swaps."""
    def __init__(self, kind):
        super().__init__(128, 64)
        self.kind = kind
        del self.f_d_gate
        if kind == 'product':
            self.f_s = nn.Sequential(nn.Linear(3*128+1,64), nn.SiLU(), nn.Linear(64,128))
        elif kind == 'gated':
            self.gate = nn.Sequential(nn.Linear(257,64), nn.SiLU(), nn.Linear(64,1), nn.Sigmoid())
        elif kind == 'node_conditioned':
            self.pair_context = nn.Sequential(nn.Linear(257,64), nn.SiLU(), nn.Linear(64,64))
            self.node_update = nn.Sequential(nn.Linear(128+64,64), nn.SiLU(), nn.Linear(64,128))
            del self.f_s
        elif kind != 'midpoint':
            raise ValueError(kind)

    def pair_updates(self, h_i, h_j, radial):
        diff = h_i-h_j
        context = torch.cat([h_i+h_j, diff.abs(), radial], dim=-1)
        if self.kind == 'product':
            z_s = self.f_s(torch.cat([h_i+h_j,diff.abs(),h_i*h_j,radial],dim=-1))
        elif self.kind == 'node_conditioned':
            c = self.pair_context(context)
            di = self.node_update(torch.cat([h_i,c],dim=-1))
            dj = self.node_update(torch.cat([h_j,c],dim=-1))
            return .5*(di+dj), .5*(di-dj)
        else:
            # The midpoint residual is exactly the existing shared z_s update.
            z_s = self.f_s(context)
            if self.kind == 'gated':
                z_s = self.gate(context)*z_s
        return z_s, torch.zeros_like(z_s)


class PairwiseEGNNOnly(nn.Module):
    """EGNN receiver-first messages on a matching, with no neighbor reduction.

    m_ij = attention(phi_e([h_i,h_j,d_ij^2])) * phi_e(...)
    h_i' = h_i + phi_h([h_i,m_ij]); likewise j from PRE-update states.
    State width 128; message and node MLP hidden widths 64. Coordinates and
    unmatched atoms are unchanged. This REPLACES the sym/asym interaction.
    """
    def __init__(self, state_nf=128, mlp_nf=64):
        super().__init__()
        self.update = SelectedPairEGNNResidual(state_nf, mlp_nf, attention=True)

    def forward(self, h, x, rows, cols):
        if not rows.numel():
            return h
        radial = (x[rows] - x[cols]).square().sum(-1, keepdim=True)
        di, dj = self.update(h[rows], h[cols], radial)
        out = h.clone()
        out[rows] = h[rows] + di
        out[cols] = h[cols] + dj
        return out


class DenseSymAsymEGCL(nn.Module):
    """Dense, directed EGNN update with sym/asym edge messages.

    For every non-self edge ``j -> i`` in a molecule, the sym/asym branch
    produces ``m_ij = z_s(h_i, h_j) + z_d(h_i, h_j)``.  As in ``E_GCL``, a
    learned scalar attention ``a_ij = sigmoid(phi_a(m_ij))`` gates that
    message before summing it at its receiver.  The node MLP is then a
    recurrent EGNN-style residual.  Coordinates are deliberately fixed,
    matching ``E_GCL_mask`` used by the preceding standard layers.
    """
    def __init__(self, state_nf=128, pair_nf=64, gate_activation='tanh',
                 use_symmetric=True, use_antisymmetric=True):
        super().__init__()
        if not use_symmetric and not use_antisymmetric:
            raise ValueError('At least one sym/asym message component must be active.')
        self.interaction = PairwiseSymAsymBottleneckLayer(state_nf, pair_nf)
        self.use_symmetric = use_symmetric
        self.use_antisymmetric = use_antisymmetric
        if gate_activation == 'tanh':
            self.interaction.f_d_gate[-1] = nn.Tanh()
        elif gate_activation == 'softsign':
            self.interaction.f_d_gate[-1] = nn.Softsign()
        elif gate_activation != 'sigmoid':
            raise ValueError(f'Unknown gate activation: {gate_activation}')
        # Exactly the scalar sigmoid attention used by E_GCL: it is a
        # continuous learned edge selector, rather than a second aggregation
        # rule or a hard/weighted frame average.
        self.att_mlp = nn.Sequential(nn.Linear(state_nf, 1), nn.Sigmoid())
        self.node_mlp = nn.Sequential(nn.Linear(2 * state_nf, state_nf), nn.SiLU(),
                                      nn.Linear(state_nf, state_nf))

    @staticmethod
    def valid_dense_edges(node_mask, n_nodes):
        """Return every valid directed non-self edge without crossing graphs.

        Flattened node ``k`` belongs to graph ``k // n_nodes``.  The old
        ``ids.repeat(n_nodes)`` column construction did not reset at graph
        boundaries, omitting almost all in-graph pairs.  Constructing both
        axes from an explicit ``[batch, n_nodes]`` grid makes the intended
        EGNN all-pairs semantics unambiguous.
        """
        total = node_mask.shape[0]
        if total % n_nodes:
            raise ValueError(f'Total nodes ({total}) is not divisible by n_nodes ({n_nodes}).')
        grid = torch.arange(total, device=node_mask.device).reshape(-1, n_nodes)
        rows = grid[:, :, None].expand(-1, n_nodes, n_nodes).reshape(-1)
        cols = grid[:, None, :].expand(-1, n_nodes, n_nodes).reshape(-1)
        active = node_mask.reshape(-1).bool()
        valid = (rows != cols) & active[rows] & active[cols]
        return rows[valid], cols[valid]

    def forward(self, h, x, node_mask, n_nodes):
        rows, cols = self.valid_dense_edges(node_mask, n_nodes)
        if not rows.numel():
            return h * node_mask
        radial = (x[rows] - x[cols]).square().sum(-1, keepdim=True)
        z_s, z_d = self.interaction.pair_updates(h[rows], h[cols], radial)
        messages = ((z_s if self.use_symmetric else 0.) +
                    (z_d if self.use_antisymmetric else 0.))
        attention = self.att_mlp(messages)
        messages = messages * attention
        aggregate = torch.zeros_like(h).index_add_(0, rows, messages)
        update = self.node_mlp(torch.cat((h, aggregate), dim=-1))
        return (h + update) * node_mask


class CenteredDifferenceDenseEGCL(nn.Module):
    """Dense sym/asym layer with a zero-centered signed difference multiplier.

    For an isolated selected pair, symmetric messages cancel and the direct
    updates are chosen as ``z_d = .5 * (k * tanh(q_ij) - 1) * (h_i - h_j)``.
    Thus ``h_i' - h_j' = k * tanh(q_ij) * (h_i - h_j)`` exactly.  In a dense
    graph every node also receives other-neighbor terms, so this remains the
    exact *per-edge pair contribution*, not an impossible global constraint
    for all pairs at once.  The learned sigmoid EGNN attention still gates the
    symmetric message; it is intentionally excluded from z_d so it cannot
    destroy the requested difference identity.
    """
    def __init__(self, state_nf=128, pair_nf=64, difference_scale=2.0):
        super().__init__()
        self.interaction = PairwiseSymAsymBottleneckLayer(state_nf, pair_nf)
        self.interaction.f_d_gate[-1] = nn.Tanh()
        self.difference_scale = float(difference_scale)
        # Symmetric context makes a_ij == a_ji, preserving the pair algebra.
        self.att_mlp = nn.Sequential(nn.Linear(state_nf, 1), nn.Sigmoid())

    def forward(self, h, x, node_mask, n_nodes):
        rows, cols = DenseSymAsymEGCL.valid_dense_edges(node_mask, n_nodes)
        if not rows.numel():
            return h * node_mask
        h_i, h_j = h[rows], h[cols]
        radial = (x[rows] - x[cols]).square().sum(dim=-1, keepdim=True)
        h_s, h_d = h_i + h_j, h_i - h_j
        z_s, _ = self.interaction.pair_updates(h_i, h_j, radial)
        gate = self.interaction.gate_values(h_s, h_d.abs(), radial)
        # The -1 cancels the incoming d before applying the zero-centered
        # multiplier. k=2 gives a range [-2, 2], allowing shrink, growth, and
        # reversal; it is fixed so the requested equation is identifiable.
        z_d = 0.5 * (self.difference_scale * gate - 1.0) * h_d
        messages = self.att_mlp(z_s) * z_s + z_d
        aggregate = torch.zeros_like(h).index_add_(0, rows, messages)
        # No generic node MLP follows the pair update: it would invalidate the
        # explicit difference recurrence even for a molecule containing only
        # this one pair.
        return (h + aggregate) * node_mask


class TripletStudy(Study):
    def before_epoch(self, model, epoch):
        if self.cfg.get('suite') == 'product_bypass_properties':
            model.n_pairwise_layers = int(epoch <= self.cfg.get('pairwise_cutoff', 1000))
        if getattr(model.pairwise_0, 'anneal_fixed_k', False):
            value = math.exp(-(epoch-1)/40.0) if epoch < 200 else 0.0
            model.pairwise_0.k.fill_(value)
        if getattr(model.pairwise_0, 'zero_k_after_150', False) and epoch > 150:
            with torch.no_grad():
                model.pairwise_0.k.zero_()
            model.pairwise_0.k.requires_grad_(False)

    def dense_push_model(self, seed, mode):
        """Seven dense EGNN layers, each augmented by a signed push branch."""
        from pairwise_mechanism_study import seed_all
        seed_all(seed)
        activation = 'softsign' if mode == 'dense_push_edge_softsign' else 'tanh'
        k_mode = 'global' if mode == 'dense_push_global_tanh' else 'edgewise'
        model = HybridEGNN(
            in_node_nf=15, in_edge_nf=0, hidden_nf=128, pairwise_nf=64,
            device=self.device, n_standard_layers=7, n_pairwise_layers=0,
            pairwise_layer_type='sym_asym_bottleneck', attention=1, node_attr=0,
            frame_selection='fixed', fast_path=True)
        for index in range(7):
            original = model._modules[f'gcl_{index}']
            push_layer = E_GCL_mask_signed_push(
                128, 128, 128, edges_in_d=0, nodes_attr_dim=0,
                act_fn=nn.SiLU(), recurrent=True, attention=1, push_nf=64,
                push_activation=activation, push_k_mode=k_mode,
                push_scale_initial=0.05).to(self.device)
            # Preserve the standard EGNN initialization. Only the signed-push
            # branch contributes additional trainable state.
            push_layer.load_state_dict(original.state_dict(), strict=False)
            model._modules[f'gcl_{index}'] = push_layer
        model.dense_push_mode = mode
        return model

    def model(self, seed, mode):
        if mode in ('dense_push_edge_softsign', 'dense_push_edge_tanh',
                    'dense_push_global_tanh'):
            return self.dense_push_model(seed, mode)
        # Construct all common modules identically BEFORE replacing interaction.
        model = super().model(seed, 'random' if mode == 'uniform' else 'baseline' if mode == 'baseline' else 'learned')
        if mode in ('dual_homo','dual_alpha','dual_mu','dual_r2','dual_lumo','dual_gap'):
            original = model.pairwise_0
            layer = PairwiseDualScale().to(self.device)
            layer.load_state_dict(original.state_dict(), strict=False)
            model.pairwise_0 = layer
        elif self.cfg.get('suite') == 'product_bypass_properties':
            model.pairwise_0 = PairwiseSymmetricVariants('product').to(self.device)
        elif mode in ('matched_learned_k','matched_zero_k','matched_freeze150'):
            original = model.pairwise_0
            layer = PairwiseResidualTanhDifferenceBottleneckLayer(
                hidden_nf=128, pairwise_nf=64, learnable_k=(mode != 'matched_zero_k'),
                initial_k=0.0 if mode == 'matched_zero_k' else 1.0).to(self.device)
            layer.load_state_dict(original.state_dict(), strict=False)
            layer.zero_k_after_150 = mode == 'matched_freeze150'
            model.pairwise_0 = layer
        elif mode in ('symmetric_product','symmetric_gated','symmetric_midpoint','pair_node_conditioned','midpoint_lumo','node_lumo','midpoint_gap','node_gap','midpoint_mu','node_mu','midpoint_alpha','node_alpha','product_alpha','product_r2','node_r2','midpoint_r2','midpoint_cv'):
            original = model.pairwise_0
            kind = {'symmetric_product':'product','symmetric_gated':'gated',
                    'symmetric_midpoint':'midpoint','pair_node_conditioned':'node_conditioned',
                    'midpoint_lumo':'midpoint','node_lumo':'node_conditioned',
                    'midpoint_gap':'midpoint','node_gap':'node_conditioned',
                    'midpoint_mu':'midpoint','node_mu':'node_conditioned',
                    'midpoint_alpha':'midpoint','node_alpha':'node_conditioned',
                    'product_alpha':'product','product_r2':'product','node_r2':'node_conditioned',
                    'midpoint_r2':'midpoint','midpoint_cv':'midpoint'}[mode]
            layer = PairwiseSymmetricVariants(kind).to(self.device)
            if kind in ('gated','midpoint'):
                layer.f_s.load_state_dict(original.f_s.state_dict())
            model.pairwise_0 = layer
        elif mode in ('ordered_antisym','odd_bottleneck'):
            original = model.pairwise_0
            layer = PairwiseOddInteraction(128, 64, 'ordered' if mode == 'ordered_antisym' else 'odd').to(self.device)
            layer.f_s.load_state_dict(original.f_s.state_dict())
            model.pairwise_0 = layer
        elif mode in ('symmetric_only','annealed_k'):
            original = model.pairwise_0
            layer = PairwiseResidualTanhDifferenceBottleneckLayer(
                hidden_nf=128, pairwise_nf=64, learnable_k=False,
                initial_k=0.0 if mode == 'symmetric_only' else 1.0).to(self.device)
            layer.load_state_dict(original.state_dict(), strict=False)
            layer.anneal_fixed_k = mode == 'annealed_k'
            model.pairwise_0 = layer
        elif mode == 'pairwise_tanh':
            model.pairwise_0.f_d_gate[-1] = nn.Tanh()
        elif mode == 'pairwise_softsign':
            model.pairwise_0.f_d_gate[-1] = nn.Softsign()
        elif mode == 'pairwise_centered_tanh':
            # Keep the exact same initial f_s/f_d weights as the ordinary
            # Hybrid(7,1), changing only its difference update equation.
            original = model.pairwise_0
            centered = PairwiseCenteredDifferenceBottleneckLayer(
                hidden_nf=128, pairwise_nf=64, difference_scale=2.0).to(self.device)
            centered.load_state_dict(original.state_dict())
            model.pairwise_0 = centered
        elif mode in ('pairwise_tanh_fixed_k1', 'pairwise_tanh_learnable_k','tanh_lumo','tanh_gap','tanh_r2','tanh_U','tanh_U0','tanh_zpve'):
            # Begin from precisely the ordinary Hybrid's pairwise MLP weights.
            # The sole architectural difference is fixed versus learnable k.
            original = model.pairwise_0
            residual_tanh = PairwiseResidualTanhDifferenceBottleneckLayer(
                hidden_nf=128, pairwise_nf=64,
                learnable_k=(mode != 'pairwise_tanh_fixed_k1'),
                initial_k=1.0).to(self.device)
            residual_tanh.load_state_dict(original.state_dict(), strict=False)
            model.pairwise_0 = residual_tanh
        elif mode in ('pairwise_softsign_learnable_k','softsign_lumo','softsign_gap','softsign_mu','softsign_cv','softsign_G','softsign_r2'):
            original = model.pairwise_0
            layer = PairwiseResidualTanhDifferenceBottleneckLayer(
                hidden_nf=128, pairwise_nf=64, learnable_k=True, initial_k=2.0).to(self.device)
            layer.f_d_gate[-1] = nn.Softsign()
            layer.load_state_dict(original.state_dict(), strict=False)
            model.pairwise_0 = layer
        elif mode == 'dense_tanh':
            model.pairwise_0 = DenseSymAsymEGCL(gate_activation='tanh').to(self.device)
            model.dense_pairwise_message_passing = True
        elif mode in ('dense_corrected_softsign_a', 'dense_corrected_softsign_b'):
            model.pairwise_0 = DenseSymAsymEGCL(gate_activation='softsign').to(self.device)
            model.dense_pairwise_message_passing = True
        elif mode == 'dense_corrected_tanh':
            model.pairwise_0 = DenseSymAsymEGCL(gate_activation='tanh').to(self.device)
            model.dense_pairwise_message_passing = True
        elif mode == 'dense_softsign_symmetric_only':
            model.pairwise_0 = DenseSymAsymEGCL(
                gate_activation='softsign', use_symmetric=True,
                use_antisymmetric=False).to(self.device)
            model.dense_pairwise_message_passing = True
        elif mode == 'dense_softsign_antisymmetric_only':
            model.pairwise_0 = DenseSymAsymEGCL(
                gate_activation='softsign', use_symmetric=False,
                use_antisymmetric=True).to(self.device)
            model.dense_pairwise_message_passing = True
        elif mode == 'dense_centered_tanh_difference':
            model.pairwise_0 = CenteredDifferenceDenseEGCL(
                difference_scale=2.0).to(self.device)
            model.dense_pairwise_message_passing = True
        if mode in ('dense5', 'dense3', 'dense2'):
            model.pairwise_0 = DenseSymAsymEGCL().to(self.device)
            model.dense_pairwise_message_passing = True
        if mode == 'egnn':
            model.pairwise_0 = PairwiseEGNNOnly().to(self.device)
        if mode == 'uniform':
            model.frame_selector_0.requires_grad_(False)
        if mode == 'scaled':
            # D: preserve learned hard frame selection, but constrain the
            # pairwise residual RMS to 10% of the incoming node-state RMS.
            import types
            layer = model.pairwise_0
            original_forward = layer.forward
            def fixed_scale(this, h, *args, **kwargs):
                updated = original_forward(h, *args, **kwargs)
                delta = updated - h
                h_rms = h.square().mean().sqrt().clamp_min(1e-8)
                d_rms = delta.square().mean().sqrt().clamp_min(1e-8)
                factor = (0.10 * h_rms / d_rms).clamp(max=10.0)
                this.last_update_scale = float(factor.detach())
                return h + factor * delta
            layer.forward = types.MethodType(fixed_scale, layer)
        return model

    def validate_baseline(self, model):
        """Verify a zeroed push branch is exactly the standard EGNN path."""
        if not hasattr(model, 'dense_push_mode'):
            return super().validate_baseline(model)
        scales = [module.push_scale for module in model.modules()
                  if isinstance(module, E_GCL_mask_signed_push)]
        saved = [scale.detach().clone() for scale in scales]
        try:
            with torch.no_grad():
                for scale in scales:
                    scale.zero_()
            return super().validate_baseline(model)
        finally:
            with torch.no_grad():
                for scale, value in zip(scales, saved):
                    scale.copy_(value)

    def run(self, mode, seed):
        if self.cfg.get('suite') == 'product_bypass_properties' and '_bypass' in mode:
            cutoff=int(mode.rsplit('bypass',1)[1])
            destination=self.root/f'seed_{seed}'/mode
            target=destination/'checkpoint.pt'
            if not target.exists():
                source=Path(self.cfg['prefix_checkpoint'])
                cp=torch.load(source,map_location='cpu',weights_only=False)
                for key in ('epochs','pairwise_layers','batch_size','lr','target','num_train','num_valid','num_test','seed'):
                    if cp['config'].get(key)!=self.cfg.get(key):
                        raise ValueError(f'Prefix checkpoint setting mismatch: {key}')
                if cp['epoch'] != cutoff or cp['seed'] != seed:
                    raise ValueError('Unexpected prefix checkpoint epoch or seed')
                if cp['config'].get('frame_cache')!=self.cfg.get('frame_cache'):
                    raise ValueError('Prefix frame cache differs')
                destination.mkdir(parents=True,exist_ok=True)
                cp['config']=self.cfg
                cp['best_val']=float('inf')
                save_pt(target,cp)
                atomic_json(destination/'branch_source.json',dict(source=str(source),epoch=cutoff,
                    optimizer_preserved=True,scheduler_preserved=True,inherited_seconds=cp['seconds']))
                print(f'{mode}: branched at epoch {cutoff}; optimizer and scheduler preserved.',flush=True)
        if self.cfg.get('suite') == 'softsign_lumo_gap_r2' and mode == 'softsign_gap' and seed == 7 and not self.cfg.get('smoke'):
            destination = self.root/f'seed_{seed}'/mode
            target = destination/'checkpoint.pt'
            if not target.exists():
                source = Path(self.cfg['gap_resume_source'])
                original_root = source.parents[4]
                controller = json.loads((original_root/'controller.json').read_text())
                if controller.get('running') or controller.get('status') != 'paused':
                    raise RuntimeError('Original study must be fully paused before importing gap checkpoint.')
                cp = torch.load(source, map_location='cpu', weights_only=False)
                old_cfg = cp['config']
                for key in ('epochs','pairwise_layers','batch_size','lr','target','num_train','num_valid','num_test'):
                    if old_cfg.get(key) != self.cfg.get(key):
                        raise ValueError(f'Gap checkpoint incompatible setting {key}')
                if cp['seed'] != seed or cp['epoch'] < 360:
                    raise ValueError('Gap checkpoint has an unexpected seed or epoch.')
                metadata = json.loads((source.parents[2]/'data_metadata.json').read_text())
                if (metadata['cache']['fingerprint'] != self.cache.metadata['fingerprint'] or
                    metadata['target_mean'] != float(self.mean) or metadata['target_mad'] != float(self.mad)):
                    raise ValueError('Gap checkpoint data, frame cache, or normalization differs.')
                probe = self.model(seed, mode)
                probe.load_state_dict(cp['model'], strict=True)
                destination.mkdir(parents=True, exist_ok=True)
                cp['config'] = self.cfg
                save_pt(target, cp)
                atomic_json(destination/'branch_source.json', dict(source=str(source), epoch=cp['epoch'], seed=seed,
                    optimizer_preserved=True, scheduler_preserved=True, data_fingerprint_verified=True))
                print(f'Imported gap seed {seed} at epoch {cp["epoch"]}; optimizer, scheduler, and history retained.', flush=True)
        return super().run(mode, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    cfg = json.loads((root/'config.json').read_text())
    lock = root/'controller.json'
    atomic_json(lock, dict(pid=os.getpid(), created=psutil.Process().create_time(), running=True))
    signal.signal(signal.SIGINT, lambda *_: (root/'pause.request').touch())
    status = 'completed'
    try:
        if (root/'pause.request').exists():
            raise InterruptedError
        study_type = TripletStudy
        if cfg.get('suite') == 'isolation':
            from isolation_study import IsolationStudy
            study_type = IsolationStudy
        if cfg.get('suite') in ('branch200','bypass_sweep'):
            from branch200_study import Branch200Study
            study_type = Branch200Study
        if cfg.get('suite') in ('bypass_early','bypass_late'):
            from bypass_early_study import IndependentEarlyStudy
            study_type = IndependentEarlyStudy
        study = study_type(root, cfg, args.gpu)
        study.run(cfg['mode'], cfg['seed'])
        result = json.loads((root/f"seed_{cfg['seed']}"/cfg['mode']/'status.json').read_text())
        if result['status'] == 'failed':
            status = 'failed'
    except (InterruptedError, FramePrecomputePaused):
        status = 'paused'
        if 'study' in locals() and hasattr(study, 'active_dir'):
            path = study.active_dir/'status.json'
            saved = json.loads(path.read_text()) if path.exists() else {}
            atomic_json(path, dict(saved, status='paused'))
    except Exception:
        status = 'error'
        raise
    finally:
        atomic_json(lock, dict(pid=os.getpid(), running=False, status=status))
    return {'completed': 0, 'paused': 75, 'failed': 2}[status]


if __name__ == '__main__':
    raise SystemExit(main())
