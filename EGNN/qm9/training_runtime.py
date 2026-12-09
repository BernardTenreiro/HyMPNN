"""Epoch-boundary checkpointing and quiet progress for QM9 runs."""
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
import time

import numpy as np
import torch
import tempfile


def seed_loss_status(losses, stable_epochs=5, zero_threshold=0.05,
                     one_target=1.0, one_tolerance=0.05):
    """Detect failed seeds from training loss; zero_threshold is legacy-only."""
    if not losses:
        return None
    if not math.isfinite(losses[-1]):
        return 'nonfinite_loss'
    recent = losses[-stable_epochs:]
    if len(recent) == stable_epochs:
        if all(abs(loss - one_target) <= one_tolerance for loss in recent):
            return 'converged_to_one'
    # Allow high initial losses to fall; abandon an upward move into/above
    # the near-one band, including a jump straight past that band.
    if (len(losses) >= 2 and losses[-1] >= one_target - one_tolerance
            and losses[-1] > losses[-2]):
        return 'increased_to_one'
    return None


def select_training_device(gpu='5070', no_cuda=False):
    """Select a visible GPU by model name, independently of CUDA numbering."""
    if no_cuda or not torch.cuda.is_available():
        return torch.device('cpu')
    names = [torch.cuda.get_device_name(index)
             for index in range(torch.cuda.device_count())]
    for index, name in enumerate(names):
        if re.search(r'\b' + re.escape(gpu) + r'\b', name):
            # Also direct implicit CUDA allocations and synchronization here.
            torch.cuda.set_device(index)
            return torch.device('cuda', index)
    visible = ', '.join(f'cuda:{index} ({name})' for index, name in enumerate(names))
    raise ValueError(f'Requested RTX {gpu} is not visible to PyTorch. '
                     f'Visible GPUs: {visible or "none"}. '
                     'Check --gpu and CUDA_VISIBLE_DEVICES, or use --no-cuda.')


def report_steps(total):
    """Up to four evenly spaced completion points, including the last."""
    count = min(4, total)
    return {(k * total + count - 1) // count - 1 for k in range(1, count + 1)}

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Each process gets its own temporary file.
    fd, temporary = tempfile.mkstemp(
        prefix=path.name + '.',
        suffix='.tmp',
        dir=path.parent
    )

    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=4)

        # Retry if Windows temporarily locks the destination.
        for attempt in range(10):
            try:
                os.replace(temporary, path)
                return

            except PermissionError:
                if attempt == 9:
                    raise

                time.sleep(0.5)

    finally:
        # Remove any temporary file left after a failed replacement.
        if os.path.exists(temporary):
            os.unlink(temporary)

class TrainingRuntime:
    def __init__(self, args):
        self.args = args
        self.path = Path(args.outf) / args.exp_name / 'checkpoint.pt'
        self.pause_requested = False
        self.last_progress = 0.0
        signal.signal(signal.SIGINT, self.request_pause)

    def request_pause(self, *_):
        self.pause_requested = True
        print('\nPause requested; finishing this epoch and saving a checkpoint.', flush=True)

    def should_pause(self):
        return self.pause_requested or (
            bool(self.args.pause_file) and Path(self.args.pause_file).exists())

    def progress(self, epoch, phase, completed, total):
        now = time.monotonic()
        if completed != total and now - self.last_progress < 0.5:
            return
        self.last_progress = now
        phase_count = 3 if epoch % self.args.test_interval == 0 else 1
        phase_index = {'train': 0, 'valid': 1, 'test': 2}[phase]
        fraction = (phase_index + completed / max(total, 1)) / phase_count
        percent = min(100, int(100 * (epoch + fraction) / self.args.epochs))
        message = f'Epoch {epoch + 1}/{self.args.epochs} | {phase} {completed}/{total}'
        if self.args.progress_events:
            print('QM9_PROGRESS ' + json.dumps({
                'percent': percent,
                'status': message + f' ({percent}%)',
            }), flush=True)
        elif sys.stdout.isatty():
            bar = '#' * (percent // 5) + '-' * (20 - percent // 5)
            print(f'\r[{bar}] {message}   ', end='\n' if completed == total else '', flush=True)

    def save(self, model, optimizer, scheduler, results, next_epoch):
        payload = {
            'args': vars(self.args), 'next_epoch': next_epoch,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'results': results,
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'cuda_device_names': ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                                  if torch.cuda.is_available() else []),
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        }
        temporary = self.path.with_suffix('.pt.tmp')
        torch.save(payload, temporary)
        os.replace(temporary, self.path)

    def restore(self, model, optimizer, scheduler):
        # Only load locally produced, trusted checkpoints (contains RNG objects).
        payload = torch.load(self.path, map_location='cpu', weights_only=False)
        ignored = {'resume', 'pause_file', 'progress_events', 'log_interval',
                   'outf', 'exp_name', 'report_every_epochs',
                   'frame_cache', 'precompute_frames_only', 'fast_training',
                   'cuda', 'no_cuda', 'gpu', 'require_gpu', 'rebuild_dataset', 'diagnose_loss_spikes',
                   'spike_threshold', 'spike_factor', 'spike_cooldown', 'spike_max_reports'}
        # Older checkpoints predate opt-in seed stopping; retain their behavior.
        saved_args = {'seed_loss_stopping': False, 'stable_epochs': 5,
                      'frame_distance_power': 1,
                      'frame_selection': 'fixed', 'max_frames': 10,
                      'frame_score_reduction': 'mean', 'selector_hidden_nf': 16,
                      'frame_temperature': 1.0, 'pairwise_egnn_update': False,
                      'pairwise_gate_activation': 'sigmoid', 'pairwise_antisymmetric_basis': 'difference',
                      'frame_temperature_schedule': 'constant', 'frame_temperature_final': 0.1,
                      'frame_anneal_epochs': 500, 'frame_anneal_sampling': False,
                      'zero_threshold': 0.05, 'one_target': 1.0, 'one_tolerance': 0.05,
                      **payload['args']}
        changed = [key for key, value in vars(self.args).items()
                   if key not in ignored and saved_args.get(key) != value]
        if changed:
            raise ValueError('Resume settings differ from checkpoint: ' + ', '.join(changed))
        model.load_state_dict(payload['model'])
        # Keep the currently selected execution backend when restoring older
        # Adam checkpoints; learning rates, moments and step counts still load.
        backends = [{key: group[key] for key in ('foreach', 'fused') if key in group}
                    for group in optimizer.param_groups]
        optimizer.load_state_dict(payload['optimizer'])
        for group, backend in zip(optimizer.param_groups, backends):
            group.update(backend)
        scheduler.load_state_dict(payload['scheduler'])
        torch.set_rng_state(payload['torch_rng'])
        if torch.cuda.is_available() and payload['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
            # On a hardware migration, continue the source GPU's stochastic
            # selection stream on the destination device rather than its idle RNG.
            target_gpu = getattr(self.args, 'gpu', None)
            source_gpu = str(payload['args'].get('gpu', target_gpu))
            if target_gpu is not None and source_gpu != str(target_gpu):
                source_names = payload.get('cuda_device_names') or [
                    torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                indices = [i for i, name in enumerate(source_names)
                           if re.search(r'\b' + re.escape(source_gpu) + r'\b', name)]
                if len(indices) != 1 or indices[0] >= len(payload['cuda_rng']):
                    raise ValueError('Cannot identify the source GPU RNG state for migration.')
                torch.cuda.set_rng_state(payload['cuda_rng'][indices[0]], torch.cuda.current_device())
                print(f'Restored RTX {source_gpu} RNG stream on RTX {self.args.gpu}.', flush=True)
        random.setstate(payload['python_rng'])
        np.random.set_state(payload['numpy_rng'])
        return payload['next_epoch'], payload['results']
