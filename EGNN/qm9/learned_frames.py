"""Differentiable hard selectors for precomputed matching candidates.

Training samples one matching per molecule and layer with hard Gumbel-softmax;
evaluation picks the highest-probability matching. The single-frame update
evaluates only the chosen matching and uses a selected-branch straight-through
gradient. The optional padded representation batches this same computation
without synchronizing the GPU to compact selected edges.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FrameSelector(nn.Module):
    """Score each graph's candidate frames using symmetric pooled context."""

    def __init__(self, node_nf, hidden_nf=16, temperature=1.0):
        super().__init__()
        if hidden_nf < 1:
            raise ValueError('selector_hidden_nf must be positive.')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('frame_temperature must be finite and positive.')
        self.temperature = float(temperature)
        self.sampling_temperature = 1.0
        self.node_projection = nn.Linear(node_nf, hidden_nf)
        self.score_mlp = nn.Sequential(
            nn.Linear(2 * hidden_nf + 2, hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, 1),
        )
        # Start close to uniform selection without blocking gradients into
        # the projection on the first optimization step.
        nn.init.normal_(self.score_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.score_mlp[-1].bias)

    def _masked_logits(self, h, x, candidates):
        mask = candidates['frame_mask']
        if mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError('frame_mask must be a [batch, frames] boolean tensor.')
        if mask.shape[1] == 0:
            raise ValueError('At least one candidate slot is required.')
        # Per-node normalization avoids turning embedding magnitude growth into
        # saturated frame choices. No coordinate direction enters the scorer.
        projected = torch.tanh(self.node_projection(F.layer_norm(h, (h.shape[-1],))))
        if 'padded_rows' in candidates:
            rows, cols = candidates['padded_rows'], candidates['padded_cols']
            pair_mask = candidates['padded_pair_mask']
            if (rows.ndim != 3 or rows.shape[:2] != mask.shape
                    or rows.shape != cols.shape or rows.shape != pair_mask.shape
                    or pair_mask.dtype != torch.bool):
                raise ValueError('Padded candidates must have matching [batch, frames, pairs] shapes.')
            pair_mask = pair_mask & mask.unsqueeze(-1)
            left, right = projected[rows], projected[cols]
            radial = candidates.get('padded_radial')
            if radial is None:
                radial = (x[rows] - x[cols]).square().sum(-1, keepdim=True)
            edge_context = torch.cat((left + right, (left - right).abs(),
                                      torch.log1p(radial)), dim=-1)
            totals = edge_context.masked_fill(~pair_mask.unsqueeze(-1), 0).sum(dim=2)
            counts = pair_mask.sum(dim=2).to(h.dtype)
            means = (totals / counts.clamp_min(1).unsqueeze(-1)).flatten(0, 1)
        else:
            rows, cols = candidates['rows'], candidates['cols']
            frame_index = candidates['frame_index']
            if rows.shape != cols.shape or rows.shape != frame_index.shape:
                raise ValueError('Candidate rows, cols and frame_index must have equal shapes.')
            left, right = projected[rows], projected[cols]
            radial = (x[rows] - x[cols]).square().sum(-1, keepdim=True)
            edge_context = torch.cat((left + right, (left - right).abs(),
                                      torch.log1p(radial)), dim=-1)
            n_frames = mask.numel()
            totals = h.new_zeros((n_frames, edge_context.shape[-1])).index_add(
                0, frame_index, edge_context)
            counts = h.new_zeros(n_frames).index_add(
                0, frame_index, h.new_ones(rows.numel()))
            means = totals / counts.clamp_min(1).unsqueeze(-1)

        # The physical score is a feature, not a fixed prior added to logits.
        # Its scale is compressed and invalid slots cannot affect the network.
        scores = candidates['scores'].to(dtype=h.dtype)
        scores = torch.where(mask, scores, torch.zeros_like(scores))
        physical_context = torch.log1p(scores.clamp_min(0)).reshape(-1, 1) / 10.0
        logits = self.score_mlp(torch.cat((means, physical_context), dim=-1))
        logits = logits.reshape(mask.shape)
        valid = mask & counts.reshape(mask.shape).gt(0)
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        return logits, valid

    def probabilities(self, h, x, candidates):
        """Return the masked categorical probabilities before hard selection."""
        logits, valid = self._masked_logits(h, x, candidates)
        logits = torch.where(valid.any(-1, keepdim=True), logits, torch.zeros_like(logits))
        probabilities = torch.softmax(logits / self.sampling_temperature, dim=-1)
        return probabilities * valid.to(probabilities.dtype)

    def forward(self, h, x, candidates, hard=True):
        logits, valid = self._masked_logits(h, x, candidates)
        # Empty graphs must stay finite even at very low temperatures.
        logits = torch.where(valid.any(-1, keepdim=True), logits, torch.zeros_like(logits))
        distribution_temperature = self.sampling_temperature if hard else self.temperature
        probabilities = torch.softmax(logits / distribution_temperature, dim=-1)
        probabilities = probabilities * valid.to(probabilities.dtype)
        self.last_probabilities = probabilities.detach()

        if not hard:
            return probabilities
        if self.training:
            selected = F.gumbel_softmax(
                logits / self.sampling_temperature, tau=self.temperature, hard=True, dim=-1)
            return selected * valid.to(selected.dtype)

        selected_indices = probabilities.argmax(dim=-1, keepdim=True)
        selected = torch.zeros_like(probabilities).scatter_(1, selected_indices, 1)
        return selected * valid.any(dim=-1, keepdim=True).to(selected.dtype)


def temperature_at_epoch(epoch_1_based, initial=1.0, final=0.1, anneal_epochs=500,
                         schedule='constant'):
    """Deterministic epoch-based schedule, including exact endpoints on resume."""
    if schedule not in ('constant', 'exponential'):
        raise ValueError('Unknown frame temperature schedule.')
    if (not math.isfinite(initial) or not math.isfinite(final)
            or not 0 < final <= initial or anneal_epochs < 2 or epoch_1_based < 1):
        raise ValueError('Temperatures must satisfy 0 < final <= initial; anneal_epochs >= 2.')
    if schedule == 'constant':
        return float(initial)
    fraction = min((epoch_1_based - 1) / (anneal_epochs - 1), 1.0)
    return float(initial * (final / initial) ** fraction)


def set_frame_temperatures(model, temperature, anneal_sampling=False):
    for module in model.modules():
        if isinstance(module, FrameSelector):
            module.temperature = temperature
            module.sampling_temperature = temperature if anneal_sampling else 1.0


def weighted_pair_update(h, rows, cols, delta_i, delta_j, edge_weights):
    """Mix matching residuals, adding the original state exactly once."""
    weights = edge_weights.reshape(-1, 1)
    updates = torch.zeros_like(h).index_add(0, rows, delta_i * weights)
    updates = updates.index_add(0, cols, delta_j * weights)
    return h + updates


def single_frame_pair_update(layer, h, x, candidates, selection):
    """Execute the legacy update on exactly one matching per molecule.

    No unselected pairwise MLP is evaluated and no frame outputs are averaged.
    The forward value is exactly the legacy assignment update. The zero-valued
    straight-through term trains the selector using the selected residual only.
    This is a biased selected-branch Gumbel surrogate, not the full mixture
    surrogate (which would require evaluating every candidate update).
    """
    if 'padded_rows' in candidates:
        return _padded_single_frame_pair_update(layer, h, x, candidates, selection)
    edge_selection = selection.reshape(-1)[candidates['frame_index']]
    keep = edge_selection.detach() > 0.5
    rows, cols = candidates['rows'][keep], candidates['cols'][keep]
    updated = layer(h, x, rows, cols)
    if torch.is_grad_enabled() and selection.requires_grad and rows.numel():
        # The actual message update above has unit weight. This term is zero
        # in forward, and only adds a gradient for the categorical decision.
        gate = edge_selection[keep]
        zero_gate = (gate - gate.detach()).unsqueeze(-1)
        residual = (updated - h).detach()
        surrogate = torch.zeros_like(h).index_add(0, rows, zero_gate * residual[rows])
        surrogate = surrogate.index_add(0, cols, zero_gate * residual[cols])
        updated = updated + surrogate
    return updated


def _padded_single_frame_pair_update(layer, h, x, candidates, selection):
    """Batch one selected matching with fixed shapes and the original update.

    Padding is redirected to an appended dummy node before calling the layer.
    Its output is discarded, so repeated padding indices never overwrite real
    atoms (including the unmatched atom of an odd-sized molecule). The layer's
    assignment and floating-point addition order remain unchanged. Only padded
    slots of the chosen frame are evaluated, never the other candidate frames.
    """
    pair_rows = candidates['padded_rows']
    if pair_rows.shape[-1] == 0:
        return h
    chosen = selection.detach().argmax(dim=-1, keepdim=True)
    gather_index = chosen.unsqueeze(-1).expand(-1, 1, pair_rows.shape[-1])
    pair_mask = candidates['padded_pair_mask'].gather(1, gather_index).squeeze(1)
    gate = selection.gather(1, chosen)
    pair_mask = pair_mask & (gate.detach() > 0.5)
    rows = pair_rows.gather(1, gather_index).squeeze(1)
    cols = candidates['padded_cols'].gather(1, gather_index).squeeze(1)
    dummy_index = h.shape[0]
    rows = rows.masked_fill(~pair_mask, dummy_index).reshape(-1)
    cols = cols.masked_fill(~pair_mask, dummy_index).reshape(-1)
    padded_h = torch.cat((h, h.new_zeros((1, h.shape[1]))), dim=0)
    padded_x = torch.cat((x, x.new_zeros((1, x.shape[1]))), dim=0)
    updated = layer(padded_h, padded_x, rows, cols)
    if torch.is_grad_enabled() and selection.requires_grad:
        # Match the original surrogate, including its rounded (updated - h)
        # residual. Padding contributes only to the discarded dummy output.
        zero_gate = (gate - gate.detach()).expand_as(pair_mask).reshape(-1, 1)
        residual = (updated - padded_h).detach()
        surrogate = torch.zeros_like(padded_h).index_add(0, rows, zero_gate * residual[rows])
        surrogate = surrogate.index_add(0, cols, zero_gate * residual[cols])
        updated = updated + surrogate
    return updated[:-1]
