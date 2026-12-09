"""Train independent Hybrid(7,1) models, bypassing interactions after a cutoff."""
import json
from pathlib import Path

from pairwise_mechanism_study import Study
from qm9.training_runtime import atomic_json


class IndependentEarlyStudy(Study):
    def before_epoch(self, model, epoch):
        cutoff = int(self.cfg['pairwise_cutoff'])
        model.n_pairwise_layers = int(epoch <= cutoff)

    def run(self, mode, seed):
        cutoff = int(mode.removeprefix('bypass'))
        if self.cfg.get('smoke', False):
            cutoff = 1
            self.cfg['epochs'] = 2
        else:
            self.cfg['epochs'] = 1000
        self.cfg['checkpoint_epochs'] = []
        self.cfg['pairwise_cutoff'] = cutoff
        return super().run(mode, seed)


def prepare_independent_runs(root, cfg):
    """Record the independent-run design before launching the workers."""
    cutoffs=cfg.get('cutoffs',[25, 50, 100])
    atomic_json(root/'independent_run_design.json', dict(
        seed=5, cutoffs=cutoffs,
        initialization='independent_from_seeded_initialization',
        source_checkpoints_used=False, shared_training_prefix=False,
        epochs=1000,
        pairwise_updates='active_through_cutoff_then_bypassed_through_epoch_1000',
        gpu_assignment={f'bypass{cutoff}': ('4060' if cutoff==max(cutoffs) else '5070') for cutoff in cutoffs},
        configuration=cfg))
