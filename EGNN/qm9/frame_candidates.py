"""Persistent, distance-aware optimized edge-color candidates for QM9 graphs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import Subset


_CACHE_VERSION = 7
_LOCAL_SEARCH_STARTS = 8


class FramePrecomputePaused(Exception):
    """Raised after a pause request at a saved precompute chunk boundary."""


def _alternating_components(edge_colors, pairs, n_atoms, first_color, second_color):
    """Return edge components induced by two color classes."""
    incident = [[] for _ in range(n_atoms)]
    selected = np.flatnonzero(
        (edge_colors == first_color) | (edge_colors == second_color))
    for edge in selected:
        left, right = pairs[edge]
        incident[int(left)].append(int(edge))
        incident[int(right)].append(int(edge))

    visited = set()
    components = []
    for start in selected:
        start = int(start)
        if start in visited:
            continue
        component = []
        stack = [int(pairs[start, 0])]
        visited_nodes = set()
        while stack:
            node = stack.pop()
            if node in visited_nodes:
                continue
            visited_nodes.add(node)
            for edge in incident[node]:
                if edge in visited:
                    continue
                visited.add(edge)
                component.append(edge)
                left, right = pairs[edge]
                stack.append(int(right if left == node else left))
        components.append(np.asarray(component, dtype=np.int64))
    return components


def _distance_aware_local_search_coloring(n_atoms, distances, method, max_frames,
                                          max_sweeps=3, n_starts=8):
    """Optimize valid round-robin colorings from deterministic relabelings."""
    if method not in ('distance_scales', 'balanced_profiles'):
        raise ValueError(f'Unsupported distance coloring method: {method}')
    pairs = np.column_stack(np.triu_indices(n_atoms, k=1))
    if len(distances) != len(pairs):
        raise ValueError('There must be one distance for every complete-graph pair.')
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError('Pair distances must be finite and non-negative.')
    if n_atoms < 2:
        return [], 'LOCAL_OPTIMUM', 0.0, 0, 0.0, 0.0
    if not isinstance(max_sweeps, int) or max_sweeps < 1:
        raise ValueError('The local-search sweep limit must be a positive integer.')
    if not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError('The local-search start count must be a positive integer.')

    n_colors = n_atoms - 1 + n_atoms % 2
    pairs_per_color = n_atoms // 2
    edge_count = len(pairs)
    started = time.perf_counter()
    edge_lookup = np.full((n_atoms, n_atoms), -1, dtype=np.int32)
    edge_lookup[pairs[:, 0], pairs[:, 1]] = np.arange(edge_count)
    n_bins = 5
    if method == 'distance_scales':
        ordered_distances = np.sort(distances, kind='stable')
        targets = [
            float(ordered_distances[color * pairs_per_color:
                                    (color + 1) * pairs_per_color].sum())
            for color in range(n_colors)
        ]
    else:
        boundaries = np.quantile(distances, np.arange(1, n_bins) / n_bins)
        bins = np.searchsorted(boundaries, distances, side='right')

    def objective(colors_by_edge):
        sums = np.bincount(colors_by_edge, weights=distances, minlength=n_colors)
        if method == 'distance_scales':
            return float(np.abs(np.sort(sums) - targets).sum())
        counts = np.zeros((n_colors, n_bins), dtype=np.int64)
        np.add.at(counts, (colors_by_edge, bins), 1)
        target = pairs_per_color * np.bincount(bins, minlength=n_bins)
        return float(np.abs(edge_count * counts - target[None, :]).sum())

    seed_values = np.asarray(np.round(np.sort(distances), 5), dtype='<f8')
    seed = int.from_bytes(hashlib.sha256(seed_values.tobytes()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    permutations = [np.arange(n_atoms)]
    permutations.extend(rng.permutation(n_atoms) for _ in range(n_starts - 1))
    best_edge_colors = None
    best_initial_objective = float('inf')
    best_objective = float('inf')
    best_sweeps = 0
    best_status = 'LOCAL_OPTIMUM'
    size = n_atoms + n_atoms % 2

    for order in permutations:
        ring = list(range(size))
        colors = [[] for _ in range(n_colors)]
        for color in range(n_colors):
            for left, right in zip(ring[:size // 2], reversed(ring[size // 2:])):
                if left < n_atoms and right < n_atoms:
                    u, v = int(order[left]), int(order[right])
                    edge = int(edge_lookup[min(u, v), max(u, v)])
                    colors[color].append(edge)
            ring = [ring[0], ring[-1], *ring[1:-1]]

        edge_colors = np.empty(edge_count, dtype=np.int16)
        for color, edges in enumerate(colors):
            edge_colors[edges] = color
        initial_objective = objective(edge_colors)
        current_objective = initial_objective
        sweeps = 0
        improved = False
        for sweep_index in range(max_sweeps):
            sweeps = sweep_index + 1
            improved = False
            for first in range(n_colors):
                for second in range(first + 1, n_colors):
                    best_component = None
                    pair_best_objective = current_objective
                    for component in _alternating_components(
                            edge_colors, pairs, n_atoms, first, second):
                        first_edges = component[edge_colors[component] == first]
                        second_edges = component[edge_colors[component] == second]
                        if len(first_edges) != len(second_edges):
                            continue
                        candidate_colors = edge_colors.copy()
                        candidate_colors[first_edges] = second
                        candidate_colors[second_edges] = first
                        candidate_objective = objective(candidate_colors)
                        if candidate_objective < pair_best_objective - 1e-12:
                            best_component = component
                            pair_best_objective = candidate_objective
                    if best_component is not None:
                        first_edges = best_component[edge_colors[best_component] == first]
                        second_edges = best_component[edge_colors[best_component] == second]
                        edge_colors[first_edges] = second
                        edge_colors[second_edges] = first
                        current_objective = pair_best_objective
                        improved = True
            if not improved:
                break

        if current_objective < best_objective - 1e-12:
            best_edge_colors = edge_colors
            best_initial_objective = initial_objective
            best_objective = current_objective
            best_sweeps = sweeps
            best_status = ('SWEEP_LIMIT'
                           if improved and sweeps == max_sweeps else 'LOCAL_OPTIMUM')

    edge_colors = best_edge_colors

    colors = []
    color_means = []
    for color in range(n_colors):
        selected = np.flatnonzero(edge_colors == color)
        frame = pairs[selected]
        frame = frame[np.lexsort((frame[:, 1], frame[:, 0]))]
        colors.append(frame)
        color_means.append(float(distances[selected].mean()))

    order = np.argsort(color_means, kind='stable')
    if method == 'distance_scales':
        retained = order[np.linspace(0, n_colors - 1,
                                     min(max_frames, n_colors), dtype=int)]
    else:
        retained = order[:max_frames]
    frames = [(colors[index], color_means[index]) for index in retained]
    return (frames, best_status, time.perf_counter() - started, best_sweeps,
            best_initial_objective, best_objective)


def _source_tensors(dataloaders):
    sources = {}
    for namespace, loader in sorted(dataloaders.items()):
        dataset = loader.dataset
        requested = np.arange(len(dataset), dtype=np.int64)
        while isinstance(dataset, Subset):
            requested = np.asarray(dataset.indices, dtype=np.int64)[requested]
            dataset = dataset.dataset
        if not hasattr(dataset, 'data'):
            raise TypeError('Frame candidates require a dataset with raw .data tensors '
                            'and batches carrying _sample_index.')
        if getattr(dataset, 'perm', None) is not None:
            requested = dataset.perm.detach().cpu().numpy()[requested]
        raw_indices = torch.from_numpy(np.ascontiguousarray(requested)).long()
        charges = dataset.data['charges'].index_select(0, raw_indices).detach().cpu().contiguous()
        positions = dataset.data['positions'].index_select(0, raw_indices).detach().cpu().contiguous()
        if charges.ndim != 2 or positions.shape != (*charges.shape, 3):
            raise ValueError('Expected charges [molecules, atoms] and positions [molecules, atoms, 3].')
        sources[namespace] = (charges, positions, raw_indices)
    return sources


def _fingerprint(sources, config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for namespace, tensors in sources.items():
        digest.update(namespace.encode())
        for tensor in tensors:
            array = tensor.numpy()
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(memoryview(array).cast('B'))
    return digest.hexdigest()


def _build_split(charges_tensor, positions_tensor, max_frames, method,
                 local_search_sweeps, max_pairs_override=None):
    charges = charges_tensor.numpy()
    positions = positions_tensor.numpy()
    if np.any(charges < 0) or not np.all(charges == np.floor(charges)):
        raise ValueError('Atomic charges must be non-negative integers.')
    mask = charges > 0
    if not np.isfinite(positions[mask]).all():
        raise ValueError('Active atom positions must be finite.')
    counts = mask.sum(axis=1)
    if counts.size and int(counts.max()) > np.iinfo(np.int16).max:
        raise ValueError('Too many atoms for the compact frame cache.')
    max_pairs = (int(counts.max()) // 2 if counts.size else 0)
    if max_pairs_override is not None:
        max_pairs = max(max_pairs, max_pairs_override)
    frame_pairs = np.full((len(charges), max_frames, max_pairs, 2), -1,
                          dtype=np.int16)
    frame_mask = np.zeros((len(charges), max_frames), dtype=bool)
    retained_scores = np.zeros((len(charges), max_frames), dtype=np.float32)
    status_counts = {'LOCAL_OPTIMUM': 0, 'SWEEP_LIMIT': 0}
    optimization_seconds = 0.0
    initial_objective_total = 0.0
    final_objective_total = 0.0
    for n_atoms in np.unique(counts):
        if n_atoms < 2:
            continue
        template = np.column_stack(np.triu_indices(int(n_atoms), k=1))
        indices = np.flatnonzero(counts == n_atoms)
        for start in range(0, len(indices), 2048):
            chosen = indices[start:start + 2048]
            active = mask[chosen]
            xyz = positions[chosen][active].reshape(len(chosen), n_atoms, 3).astype(np.float64)
            rows, cols = template[:, 0], template[:, 1]
            distances = np.sqrt(np.square(xyz[:, rows] - xyz[:, cols]).sum(axis=-1))
            if method == 'round_robin_mass':
                # Same exact factorization and physical top-ten ranking as the
                # original soft-selector experiments; no distance optimization.
                # Preserve the original QM9 physical-score precision.
                mass_table = np.arange(101, dtype=np.float64)
                for z_value, mass in {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998}.items():
                    mass_table[z_value] = mass
                z = charges[chosen][active].reshape(len(chosen), n_atoms).astype(np.int64)
                masses = mass_table[np.clip(z, 0, len(mass_table) - 1)]
                ring = list(range(int(n_atoms + n_atoms % 2)))
                frames = []
                for _ in range(len(ring) - 1):
                    pairs = [(min(a, b), max(a, b)) for a, b in
                             zip(ring[:len(ring) // 2], reversed(ring[len(ring) // 2:]))
                             if a < n_atoms and b < n_atoms]
                    frames.append(np.asarray(pairs, dtype=np.int64))
                    ring = [ring[0], ring[-1], *ring[1:-1]]
                all_scores = []
                for frame in frames:
                    left, right = frame.T
                    d2 = np.square(xyz[:, left] - xyz[:, right]).sum(-1).clip(1e-16)
                    all_scores.append((masses[:, left] * masses[:, right] / d2).mean(-1))
                all_scores = np.stack(all_scores, axis=1)
                order = np.argsort(-all_scores, axis=1, kind='stable')[:, :max_frames]
                for batch_index, sample_index in enumerate(chosen):
                    for frame_index, color in enumerate(order[batch_index]):
                        frame = frames[color]
                        frame_pairs[sample_index, frame_index, :len(frame)] = frame
                        frame_mask[sample_index, frame_index] = True
                        retained_scores[sample_index, frame_index] = all_scores[batch_index, color]
                continue
            for batch_index, sample_index in enumerate(chosen):
                (selected, status, elapsed, _, initial_objective,
                 final_objective) = _distance_aware_local_search_coloring(
                    int(n_atoms), distances[batch_index], method, max_frames,
                    local_search_sweeps, _LOCAL_SEARCH_STARTS)
                status_counts[status] += 1
                optimization_seconds += elapsed
                initial_objective_total += initial_objective
                final_objective_total += final_objective
                for frame_index, (frame, score) in enumerate(selected):
                    frame_pairs[sample_index, frame_index, :len(frame)] = frame
                    frame_mask[sample_index, frame_index] = True
                    retained_scores[sample_index, frame_index] = score
    return {'atom_counts': torch.from_numpy(counts.astype(np.int16)),
            'frame_pairs': torch.from_numpy(frame_pairs),
            'frame_mask': torch.from_numpy(frame_mask),
            'scores': torch.from_numpy(retained_scores),
            'coloring_status_counts': status_counts,
            'optimization_seconds': optimization_seconds,
            'initial_objective_total': initial_objective_total,
            'final_objective_total': final_objective_total}


class FrameCandidateCache:
    """Small CPU lookup table; assemble selected batches without Python per-edge work."""

    def __init__(self, splits, metadata):
        self.splits = splits
        self.metadata = metadata
        self.max_frames = int(metadata['max_frames'])
        self._arrays = {name: {key: tensor.numpy() for key, tensor in split.items()}
                        for name, split in splits.items()}
        self._raw_lookups = {}
        for name, arrays in self._arrays.items():
            raw_indices = arrays['raw_indices'].astype(np.int64)
            lookup = np.full(int(raw_indices.max()) + 1 if raw_indices.size else 0,
                             -1, dtype=np.int64)
            lookup[raw_indices] = np.arange(len(raw_indices), dtype=np.int64)
            self._raw_lookups[name] = lookup

    def __len__(self):
        return sum(len(split['atom_counts']) for split in self.splits.values())

    def assemble(self, sample_indices, atom_mask, n_nodes, device, namespace, padded=False):
        """Return all candidate pairs and a graph-local frame mask for this batch.

        Frame IDs are flattened as graph * max_frames + candidate. Compact
        atom ranks are mapped through the current atom mask, so padding holes
        and collate_fn's batch-wise removal of all-padding columns are safe.
        """
        if sample_indices is None:
            raise ValueError('Frame candidates require batch _sample_index values.')
        if namespace not in self._arrays:
            raise KeyError(f'Unknown frame-cache split: {namespace}')
        samples = sample_indices.detach().cpu().reshape(-1).numpy().astype(np.int64)
        arrays = self._arrays[namespace]
        lookup = self._raw_lookups[namespace]
        if np.any(samples < 0) or np.any(samples >= len(lookup)):
            raise RuntimeError('Frame candidate cache miss for indexed samples.')
        sample_rows = lookup[samples]
        if np.any(sample_rows < 0):
            raise RuntimeError('Frame candidate cache miss for indexed samples.')
        mask = atom_mask.detach().cpu().reshape(len(samples), n_nodes).numpy().astype(bool)
        counts = arrays['atom_counts'][sample_rows].astype(np.int64)
        if not np.array_equal(mask.sum(axis=1), counts):
            raise ValueError('Batch atom counts differ from cached molecules.')
        frame_mask = arrays['frame_mask'][sample_rows]
        local_pairs = arrays['frame_pairs'][sample_rows].astype(np.int64)
        keep = frame_mask[..., None] & (local_pairs[..., 0] >= 0)
        # Stable sorting puts real atoms first, retaining their source order.
        node_map = np.argsort(~mask, axis=1, kind='stable')
        graph_ids = np.arange(len(samples), dtype=np.int64)
        if n_nodes:
            pairs = node_map[graph_ids[:, None, None, None],
                             np.maximum(local_pairs, 0)]
            pairs = pairs + graph_ids[:, None, None, None] * n_nodes
        else:
            pairs = np.empty((0, 2), dtype=np.int64)
        def transfer(array):
            return torch.from_numpy(np.ascontiguousarray(array)).to(device, non_blocking=True)

        if padded:
            if not n_nodes:
                raise ValueError('Padded candidates require at least one node slot.')
            used_slots = np.flatnonzero(keep.any(axis=(0, 1)))
            slots = int(used_slots[-1]) + 1 if used_slots.size else 0
            pairs, keep = pairs[:, :, :slots], keep[:, :, :slots]
            # Fixed-shape matching tables avoid GPU boolean compaction at each
            # pairwise layer. Invalid entries never update a real node.
            edges = transfer(np.moveaxis(pairs, -1, 0))
            return {'padded_rows': edges[0], 'padded_cols': edges[1],
                    'padded_pair_mask': transfer(keep),
                    'frame_mask': transfer(frame_mask),
                    'scores': transfer(arrays['scores'][sample_rows])}
        if n_nodes:
            pairs = pairs[keep]
        frame_indices = np.broadcast_to(
            graph_ids[:, None, None] * self.max_frames +
            np.arange(self.max_frames, dtype=np.int64)[None, :, None], keep.shape)[keep]

        edges = transfer(pairs.T)
        return {'rows': edges[0], 'cols': edges[1],
                'frame_index': transfer(frame_indices),
                'frame_mask': transfer(frame_mask),
                'scores': transfer(arrays['scores'][sample_rows])}


def precompute_frame_candidates(dataloaders, cache_path=None, max_frames=10,
                                decomposition_method='distance_scales',
                                local_search_sweeps=3, pause_file=None):
    """Load or build candidates for the selected molecules in supplied splits.

    Intermediate chunks permit interrupted precomputes to resume. The content
    fingerprint covers geometry, selected raw molecule IDs and search settings.
    Cache writes are atomic and batches map raw IDs through each split's lookup.
    """
    if not isinstance(max_frames, int) or not 1 <= max_frames <= 10:
        raise ValueError('max_frames must be an integer from 1 to 10')
    if decomposition_method not in ('distance_scales', 'balanced_profiles', 'round_robin_mass'):
        raise ValueError('Unknown decomposition_method: ' + decomposition_method)
    if not isinstance(local_search_sweeps, int) or local_search_sweeps < 1:
        raise ValueError('local_search_sweeps must be a positive integer')
    started = time.perf_counter()
    config = {'cache_version': _CACHE_VERSION,
              'coloring': 'alternating_cycle_local_search',
              'decomposition_method': decomposition_method,
              'max_frames': max_frames,
              'local_search_sweeps': local_search_sweeps,
              'local_search_starts': _LOCAL_SEARCH_STARTS,
              'distance_bins': 5 if decomposition_method == 'balanced_profiles' else None}
    if decomposition_method == 'round_robin_mass':
        config.update(coloring='round_robin', distance_power=2, score_reduction='mean',
                      local_search_sweeps=0, local_search_starts=0)
    sources = _source_tensors(dataloaders)
    if decomposition_method == 'round_robin_mass':
        # A full-data cache can be shared across seeds despite dataset.perm.
        sources = {name: tuple(tensor[torch.argsort(tensors[2])] for tensor in tensors)
                   for name, tensors in sources.items()}
    fingerprint = _fingerprint(sources, config)
    path = Path(cache_path) if cache_path else None
    if path is not None and path.is_file():
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('metadata', {}).get('fingerprint') == fingerprint:
            metadata = {**payload['metadata'], 'cache_hit': True,
                        'precompute_seconds': time.perf_counter() - started}
            print(f'Loaded frame candidates for {metadata["molecules"]:,} molecules '
                  f'from {path}', flush=True)
            return FrameCandidateCache(payload['splits'], metadata)
        print(f'Frame cache fingerprint changed; rebuilding {path}', flush=True)
    splits = {}
    all_status_counts = {'LOCAL_OPTIMUM': 0, 'SWEEP_LIMIT': 0}
    total_optimization_seconds = 0.0
    initial_objective_total = 0.0
    final_objective_total = 0.0
    part_root = (path.with_name(path.name + '.parts') / fingerprint
                 if path is not None else None)
    if part_root is not None:
        part_root.mkdir(parents=True, exist_ok=True)
    chunk_size = 2048 if decomposition_method == 'round_robin_mass' else 16
    for name, (charges, positions, raw_indices) in sources.items():
        print(f'Preparing learned-frame candidates: {name} ({len(charges):,} molecules)',
              flush=True)
        expected_max_pairs = int((charges > 0).sum(dim=1).max().item()) // 2
        chunks = []
        for start in range(0, len(charges), chunk_size):
            if pause_file and Path(pause_file).is_file():
                raise FramePrecomputePaused(
                    f'Frame precompute paused after saved chunks; resume from {path}.')
            stop = min(start + chunk_size, len(charges))
            part_path = (part_root / f'{name}_{start:08d}.pt'
                         if part_root is not None else None)
            if part_path is not None and part_path.is_file():
                part = torch.load(part_path, map_location='cpu', weights_only=True)
            else:
                part = _build_split(
                    charges[start:stop], positions[start:stop], max_frames,
                    decomposition_method, local_search_sweeps,
                    max_pairs_override=expected_max_pairs)
                part['raw_indices'] = raw_indices[start:stop]
                if part_path is not None:
                    descriptor, temporary = tempfile.mkstemp(
                        prefix=part_path.name + '.', suffix='.tmp', dir=part_path.parent)
                    os.close(descriptor)
                    try:
                        torch.save(part, temporary)
                        os.replace(temporary, part_path)
                    finally:
                        if os.path.exists(temporary):
                            os.unlink(temporary)
            for status in all_status_counts:
                all_status_counts[status] += part['coloring_status_counts'][status]
            total_optimization_seconds += part['optimization_seconds']
            initial_objective_total += part['initial_objective_total']
            final_objective_total += part['final_objective_total']
            chunks.append(part)
            print(f'  {name}: {stop:,}/{len(charges):,} molecules cached', flush=True)

        split = {}
        for key in ('atom_counts', 'frame_pairs', 'frame_mask', 'scores', 'raw_indices'):
            split[key] = torch.cat([chunk[key] for chunk in chunks], dim=0)
        splits[name] = split
    metadata = {**config, 'fingerprint': fingerprint,
                'molecules': sum(len(split['atom_counts']) for split in splits.values()),
                'split_sizes': {name: len(split['atom_counts']) for name, split in splits.items()},
                'coloring_status_counts': all_status_counts,
                'optimization_seconds': total_optimization_seconds,
                'initial_objective_total': initial_objective_total,
                'final_objective_total': final_objective_total,
                'cache_hit': False, 'precompute_seconds': time.perf_counter() - started}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
        os.close(descriptor)
        try:
            torch.save({'metadata': metadata, 'splits': splits}, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    print(f'Frame candidates ready: {metadata["molecules"]:,} molecules, '
          f'at most {max_frames} frames each, {time.perf_counter() - started:.2f}s', flush=True)
    return FrameCandidateCache(splits, metadata)
