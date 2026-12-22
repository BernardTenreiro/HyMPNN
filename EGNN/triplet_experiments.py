"""Persistent three-condition supervisor, with a shared seed and failure budget."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
from qm9.training_runtime import atomic_json

ROOT = Path(__file__).resolve().parents[1]
MODES = ('learned', 'uniform', 'egnn')
GPUS = dict(learned='5070', uniform='5070', egnn='4060')
SEEDS = [5, 3, 2]

def apply_gpu_routing(defaults, path):
    """Read controller-only routing without altering worker/checkpoint configs."""
    result = dict(defaults)
    if path.exists():
        routing = json.loads(path.read_text())
        if not isinstance(routing, dict) or any(k not in defaults or v not in ('4060','5070') for k,v in routing.items()):
            raise ValueError('Invalid matched-k GPU routing file.')
        result.update(routing)
    return result

def gpu_slot_available(mode, active, gpus, limits):
    limit = limits.get(gpus[mode])
    return limit is None or sum(gpus[m] == gpus[mode] for m in active) < limit

def next_retry_seed(cfg, mode, current):
    order = cfg.get('seed_fallback_order', {}).get(mode)
    if order:
        if current in order and order.index(current)+1 < len(order):
            return order[order.index(current)+1]
        return max(current+1,max(order)+1)
    return max(current+1,cfg.get('first_fallback_seed',current+1))


def alive(record):
    try:
        return abs(psutil.Process(record['pid']).create_time()-record['created']) < 1
    except (psutil.Error, KeyError):
        return False


def pause_existing(exclude=None):
    """Cooperatively pause workspace experiment processes; never kill jobs."""
    waiting = []
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if process.pid == os.getpid() or 'python' not in (process.info['name'] or '').lower():
                continue
            cmd = process.info['cmdline'] or []
            scripts = [c for c in cmd if c.endswith('.py')]
            if not scripts or not any(Path(c).name.startswith(('run_', 'main_qm9', 'parallel_mechanism', 'pairwise_mechanism', 'triplet_')) for c in scripts):
                continue
            cwd = Path(process.cwd()).resolve()
            if not (cwd == ROOT or ROOT in cwd.parents or any(str(ROOT).lower() in c.lower() for c in scripts)):
                continue
            paths = []
            for flag in ('--pause_file', '--pause-file', '--root', '--output-root'):
                if flag in cmd:
                    value = Path(cmd[cmd.index(flag)+1])
                    value = value if value.is_absolute() else cwd/value
                    paths.append(value if 'pause' in flag else value/'pause.request')
            if exclude and any(exclude == p.parent or exclude in p.parents for p in paths):
                continue
            if not paths:
                raise RuntimeError(f'Cannot locate cooperative pause path for experiment PID {process.pid}: {scripts}')
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            waiting.append(process)
            print(f'Pause requested for existing experiment PID {process.pid}', flush=True)
        except psutil.NoSuchProcess:
            continue
    if not waiting:
        print('No existing training experiments are running.', flush=True)
    deadline = time.monotonic()+1800
    while waiting:
        waiting = [p for p in waiting if p.is_running()]
        if time.monotonic() > deadline:
            raise RuntimeError('Existing experiments have not paused; refusing GPU overlap.')
        if waiting:
            time.sleep(2)


def switch_required(failures):
    return max(failures.values(), default=0) >= 2 or sum(v > 0 for v in failures.values()) >= 2


def new_group(index):
    return dict(seed_index=index, failures={m: 0 for m in MODES}, pending_switch=False,
                workers={m: dict(attempt=1, status='ready') for m in MODES}, events=[])


def seed_for_worker(cfg, state, mode):
    """Resolve a run seed, including rotated per-mode seed groups."""
    if cfg.get('retry_next_seed'):
        return state['workers'][mode].get('seed', cfg.get('mode_seeds', {}).get(mode, cfg.get('starting_seed', 1)))
    groups = cfg.get('mode_seed_groups')
    if groups:
        return groups[state['seed_index']][mode]
    return cfg.get('mode_seeds', {}).get(mode, SEEDS[state['seed_index']])


def worker_dir(root, state, mode, cfg=None):
    seed = seed_for_worker(cfg, state, mode) if cfg else SEEDS[state['seed_index']]
    return root/f"seed_{seed}"/f"{mode}_attempt_{state['workers'][mode]['attempt']}"


def configure_worker(root, state, cfg, mode):
    folder = worker_dir(root, state, mode, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'config.json'
    if not path.exists():
        seed = seed_for_worker(cfg, state, mode)
        worker_cfg=dict(cfg, mode=mode, seed=seed, frame_cache=str(root/'frames.pt'))
        if cfg.get('suite') in ('softsign_multitarget','softsign_multitarget_cv','softsign_lumo_gap_G_stable','softsign_lumo_gap_r2','tanh_lumo_gap_r2','tanh_energies_r2'):
            target={'softsign_lumo':'lumo','softsign_gap':'gap','softsign_mu':'mu','softsign_cv':'Cv','softsign_G':'G','softsign_r2':'r2','tanh_lumo':'lumo','tanh_gap':'gap','tanh_r2':'r2','tanh_U':'U','tanh_U0':'U0','tanh_zpve':'zpve'}[mode]
            worker_cfg.update(target=target, lr=0.001 if target in ('lumo','gap') else 0.0005)
        if cfg.get('suite') in ('lumo_gap_pair_variants','lumo_gap_mu_queued','lumo_gap_alpha_retry'):
            worker_cfg.update(target={'midpoint_lumo':'lumo','node_lumo':'lumo',
                                      'midpoint_gap':'gap','node_gap':'gap',
                                      'midpoint_mu':'mu','node_mu':'mu',
                                      'midpoint_alpha':'alpha','node_alpha':'alpha'}[mode],
                              lr=.0005 if mode in ('midpoint_mu','node_mu','midpoint_alpha','node_alpha') else .001)
        if cfg.get('suite') == 'alpha_r2_cv_staged':
            worker_cfg.update(target={'product_alpha':'alpha','node_alpha':'alpha',
                                      'product_r2':'r2','node_r2':'r2',
                                      'midpoint_r2':'r2','midpoint_cv':'Cv'}[mode],lr=.0005)
        if cfg.get('suite') == 'dual_scale_homo_alpha_mu':
            worker_cfg.update(target={'dual_homo':'homo','dual_alpha':'alpha','dual_mu':'mu'}[mode],
                              lr=.001 if mode=='dual_homo' else .0005)
        if cfg.get('suite') == 'dual_scale_r2_lumo_gap':
            worker_cfg.update(target={'dual_r2':'r2','dual_lumo':'lumo','dual_gap':'gap'}[mode], lr=.0005)
        if cfg.get('suite') == 'product_bypass_properties':
            target=mode.split('_',1)[0]
            worker_cfg.update(target=target, lr=.001 if target=='homo' else .0005,
                              checkpoint_epochs=[150,300])
            if mode.endswith('_prefix'):
                worker_cfg['stop_after_epoch']=300
            else:
                cutoff=int(mode.rsplit('bypass',1)[1])
                prefix_mode=f'{target}_prefix'
                prefix_dir=worker_dir(root,state,prefix_mode,cfg)
                worker_cfg.update(pairwise_cutoff=cutoff,
                    prefix_checkpoint=str(prefix_dir/f'seed_{seed}'/prefix_mode/f'epoch_{cutoff}.pt'))
        atomic_json(path, worker_cfg)
    return folder


def main():
    global MODES, GPUS, SEEDS
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--add-u', action='store_true', help='On paused tanh study resume, add independent U worker on 4060.')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--pause-existing', action='store_true')
    p.add_argument('--independent-failures', action='store_true',
                   help='Let unaffected workers finish when one worker fails or errors.')
    p.add_argument('--suite', choices=['original','isolation','branch200','bypass_sweep','bypass_early','bypass_late','scale_abd','dense_symasym','dense_activations','dense_corrected_attention','dense_component_ablation','pairwise_signed_gates','pairwise_residual_tanh_k','dense_egnn_push','pairwise_alpha','alpha_baseline_comparison','softsign_multitarget','softsign_multitarget_cv','softsign_lumo_gap_G_stable','softsign_lumo_gap_r2','tanh_lumo_gap_r2','tanh_energies_r2','homo_antisym_four'], default='original')
    p._option_string_actions['--suite'].choices.append('homo_symmetric_staged')
    p._option_string_actions['--suite'].choices.append('homo_matched_k')
    p._option_string_actions['--suite'].choices.append('lumo_gap_pair_variants')
    p._option_string_actions['--suite'].choices.append('lumo_gap_mu_queued')
    p._option_string_actions['--suite'].choices.append('lumo_gap_alpha_retry')
    p._option_string_actions['--suite'].choices.append('alpha_r2_cv_staged')
    p._option_string_actions['--suite'].choices.append('product_bypass_properties')
    p._option_string_actions['--suite'].choices.append('dual_scale_homo_alpha_mu')
    p._option_string_actions['--suite'].choices.append('dual_scale_r2_lumo_gap')
    a = p.parse_args()
    root = a.root.resolve()
    if a.pause_existing:
        pause_existing(root)
    if a.resume:
        cfg = json.loads((root/'config.json').read_text())
        # Permit an explicitly requested independent resume to upgrade an
        # older run configuration without changing its model hyperparameters.
        if a.independent_failures and not cfg.get('independent_failures', False):
            cfg['independent_failures'] = True
            atomic_json(root/'config.json', cfg)
        state = json.loads((root/'state.json').read_text())
    else:
        if root.exists():
            raise ValueError('Output root exists. Use Resume or a fresh OutputRoot.')
        cfg = dict(epochs=1000, pairwise_layers=1, batch_size=96, lr=.001,
                   report_every=5, diagnostic_every=100, eval_train=2048,
                   num_train=-1, num_valid=-1, num_test=-1, branch_epochs=[],
                   record_frames=True, fail_fast=True, cpu=a.cpu,
                   independent_failures=a.independent_failures)
        if a.suite == 'isolation':
            cfg['suite']='isolation'
            MODES=('egnn8','isolated','bypass300')
            GPUS=dict(egnn8='5070',isolated='5070',bypass300='4060')
        if a.suite == 'branch200':
            cfg['suite']='branch200'
            MODES=('normal','isolated200','bypass200')
            GPUS=dict(normal='5070',isolated200='5070',bypass200='4060')
            SEEDS=[5]  # Only this seed has the matching saved (7,1) prefix.
        if a.suite == 'bypass_sweep':
            cfg['suite']='bypass_sweep'
            MODES=('bypass100','bypass200','bypass300')
            GPUS=dict(bypass100='5070',bypass200='5070',bypass300='4060')
            SEEDS=[5]
        if a.suite == 'bypass_early':
            cfg['suite']='bypass_early'
            MODES=('bypass25','bypass50','bypass100')
            GPUS=dict(bypass25='5070',bypass50='5070',bypass100='4060')
            SEEDS=[5]
        if a.suite == 'bypass_late':
            cfg['suite']='bypass_late'
            cfg['cutoffs']=[150,200,250]
            MODES=('bypass150','bypass200','bypass250')
            GPUS=dict(bypass150='5070',bypass200='5070',bypass250='4060')
            SEEDS=[5]
        if a.suite == 'scale_abd':
            cfg['suite']='scale_abd'
            MODES=('baseline','learned','scaled')
            GPUS=dict(baseline='5070',learned='4060',scaled='4060')
            SEEDS=[5]
        if a.suite == 'dense_symasym':
            cfg['suite']='dense_symasym'
            MODES=('dense5','dense3','dense2')
            GPUS=dict(dense5='5070',dense3='5070',dense2='4060')
            SEEDS=[5]
            cfg['mode_seeds']={'dense5':5,'dense3':3,'dense2':2}
        if a.suite == 'dense_activations':
            cfg['suite']='dense_activations'
            MODES=('pairwise_tanh','pairwise_softsign','dense_tanh')
            GPUS=dict(pairwise_tanh='5070',pairwise_softsign='5070',dense_tanh='4060')
            SEEDS=[5]
        if a.suite == 'dense_corrected_attention':
            # Independent fresh runs: no checkpoint created with the former
            # incorrect dense edge index can be restored into this study.
            cfg['suite']='dense_corrected_attention'
            MODES=('dense_corrected_softsign_a','dense_corrected_softsign_b','dense_corrected_tanh')
            GPUS=dict(dense_corrected_softsign_a='5070', dense_corrected_softsign_b='5070',
                      dense_corrected_tanh='4060')
            SEEDS=[5,3,2]
            # Softsign/tanh share a seed for an activation-only comparison;
            # the second 5070 worker gives softsign an independent seed.  A
            # group failure rotates every member to a fresh successful seed.
            cfg['mode_seed_groups']=[
                {'dense_corrected_softsign_a': 5, 'dense_corrected_softsign_b': 3,
                 'dense_corrected_tanh': 5},
                {'dense_corrected_softsign_a': 3, 'dense_corrected_softsign_b': 2,
                 'dense_corrected_tanh': 3},
                {'dense_corrected_softsign_a': 2, 'dense_corrected_softsign_b': 5,
                 'dense_corrected_tanh': 2},
            ]
        if a.suite == 'dense_component_ablation':
            cfg['suite']='dense_component_ablation'
            MODES=('dense_softsign_symmetric_only',
                   'dense_softsign_antisymmetric_only',
                   'dense_centered_tanh_difference')
            GPUS=dict(dense_softsign_symmetric_only='5070',
                      dense_softsign_antisymmetric_only='5070',
                      dense_centered_tanh_difference='4060')
            SEEDS=[5,3,2]
            # Each scientific ablation is meaningful on its own. A collapse
            # in one should never discard the other two conditions.
            cfg['independent_failures']=True
        if a.suite == 'pairwise_signed_gates':
            cfg['suite']='pairwise_signed_gates'
            MODES=('pairwise_tanh','pairwise_centered_tanh','pairwise_softsign')
            GPUS=dict(pairwise_tanh='5070', pairwise_centered_tanh='5070',
                      pairwise_softsign='4060')
            SEEDS=[5,3,2]
            cfg['independent_failures']=True
        if a.suite == 'pairwise_residual_tanh_k':
            cfg['suite']='pairwise_residual_tanh_k'
            MODES=('pairwise_tanh_fixed_k1', 'pairwise_tanh_learnable_k',
                   'pairwise_softsign')
            GPUS=dict(pairwise_tanh_fixed_k1='5070',
                      pairwise_tanh_learnable_k='5070',
                      pairwise_softsign='4060')
            SEEDS=[5,3,2]
            cfg['independent_failures']=True
        if a.suite == 'dense_egnn_push':
            cfg['suite']='dense_egnn_push'
            MODES=('dense_push_edge_softsign', 'dense_push_edge_tanh',
                   'dense_push_global_tanh')
            GPUS=dict(dense_push_edge_softsign='5070',
                      dense_push_edge_tanh='5070',
                      dense_push_global_tanh='4060')
            SEEDS=[5,3,2]
            cfg['independent_failures']=True
        if a.suite == 'pairwise_alpha':
            cfg.update(suite='pairwise_alpha', target='alpha', independent_failures=True,
                       lr=0.0005)
            MODES=('pairwise_tanh_learnable_k','pairwise_softsign_learnable_k','pairwise_softsign')
            GPUS=dict(pairwise_tanh_learnable_k='5070',pairwise_softsign_learnable_k='5070',pairwise_softsign='4060')
            SEEDS=[5,3,2]
        if a.suite == 'alpha_baseline_comparison':
            cfg.update(suite='alpha_baseline_comparison', target='alpha', independent_failures=True, lr=0.0005, seed_order=[3,5,2])
            MODES=('pairwise_softsign_learnable_k','pairwise_tanh_learnable_k','baseline')
            GPUS=dict(pairwise_softsign_learnable_k='5070',pairwise_tanh_learnable_k='5070',baseline='4060')
            SEEDS=[3,5,2]
        if a.suite == 'softsign_multitarget':
            cfg.update(suite='softsign_multitarget', independent_failures=True, seed_order=[3,5,2])
            MODES=('softsign_lumo','softsign_mu','softsign_gap')
            GPUS=dict(softsign_lumo='5070',softsign_mu='5070',softsign_gap='4060')
            SEEDS=[3,5,2]
        if a.suite == 'softsign_multitarget_cv':
            cfg.update(suite='softsign_multitarget_cv', independent_failures=True, retry_next_seed=True)
            MODES=('softsign_lumo','softsign_cv','softsign_gap')
            GPUS=dict(softsign_lumo='5070',softsign_cv='5070',softsign_gap='4060')
            SEEDS=[1]
        if a.suite == 'softsign_lumo_gap_G_stable':
            cfg.update(suite='softsign_lumo_gap_G_stable', independent_failures=True,
                       retry_next_seed=True, starting_seed=8, lr=0.0005)
            MODES=('softsign_lumo','softsign_gap','softsign_G')
            GPUS=dict(softsign_lumo='5070',softsign_gap='5070',softsign_G='4060')
            SEEDS=[8]
        if a.suite == 'softsign_lumo_gap_r2':
            cfg.update(suite='softsign_lumo_gap_r2', independent_failures=True,
                       retry_next_seed=True, starting_seed=8, lr=0.0005,
                       gap_resume_source=str(ROOT/'qm9/experiments/hybrid_softsign_multitarget_cv_independent/seed_7/softsign_gap_attempt_1/seed_7/softsign_gap/checkpoint.pt'))
            MODES=('softsign_lumo','softsign_gap','softsign_r2')
            GPUS=dict(softsign_lumo='5070',softsign_gap='5070',softsign_r2='4060')
            SEEDS=[8]
        if a.suite == 'tanh_lumo_gap_r2':
            cfg.update(suite='tanh_lumo_gap_r2',independent_failures=True,
                       retry_next_seed=True,starting_seed=5,first_fallback_seed=9,lr=0.0005)
            MODES=('tanh_lumo','tanh_gap','tanh_r2')
            GPUS=dict(tanh_lumo='5070',tanh_gap='5070',tanh_r2='4060')
            SEEDS=[5]
        if a.suite == 'tanh_energies_r2':
            cfg.update(suite='tanh_energies_r2', independent_failures=True,
                       retry_next_seed=True, starting_seed=5, lr=0.0005)
            MODES=('tanh_U','tanh_U0','tanh_zpve','tanh_r2')
            GPUS=dict(tanh_U='5070',tanh_U0='5070',tanh_zpve='5070',tanh_r2='4060')
            SEEDS=[5]
        if a.suite == 'homo_antisym_four':
            cfg.update(suite='homo_antisym_four', target='homo', independent_failures=True, lr=0.001)
            MODES=('ordered_antisym','odd_bottleneck','symmetric_only','annealed_k')
            GPUS=dict(ordered_antisym='5070',odd_bottleneck='5070',symmetric_only='4060',annealed_k='4060')
            SEEDS=[5]
        if a.suite == 'homo_symmetric_staged':
            cfg.update(suite='homo_symmetric_staged', target='homo', independent_failures=True, lr=.001)
            MODES=('symmetric_product','symmetric_gated','symmetric_midpoint','pair_node_conditioned')
            GPUS={mode:'5070' for mode in MODES}
            SEEDS=[5]
        if a.suite == 'homo_matched_k':
            cfg.update(suite='homo_matched_k', target='homo', independent_failures=True, lr=.001)
            MODES=('matched_learned_k','matched_zero_k','matched_freeze150')
            GPUS=dict(matched_learned_k='5070',matched_zero_k='5070',matched_freeze150='4060')
            SEEDS=[3]
        if a.suite == 'lumo_gap_pair_variants':
            cfg.update(suite='lumo_gap_pair_variants', independent_failures=True,
                       retry_next_seed=True, starting_seed=5, first_fallback_seed=9, lr=.001)
            MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap')
            GPUS=dict(midpoint_lumo='5070',node_lumo='5070',midpoint_gap='5070',node_gap='4060')
            SEEDS=[5]
        if a.suite == 'lumo_gap_mu_queued':
            MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap','midpoint_mu','node_mu')
            GPUS={m:('4060' if m.endswith('_mu') else '5070') for m in MODES}
            cfg.update(suite='lumo_gap_mu_queued', independent_failures=True, lr=.001,
                       mode_seeds={'midpoint_lumo':16,'node_lumo':16,'midpoint_gap':24,'node_gap':24,'midpoint_mu':3,'node_mu':3},
                       gpu_slots={'5070':2,'4060':1})
            SEEDS=[5]
        if a.suite == 'lumo_gap_alpha_retry':
            MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap','midpoint_alpha','node_alpha')
            GPUS={m:('4060' if m.endswith('_alpha') else '5070') for m in MODES}
            cfg.update(suite='lumo_gap_alpha_retry',independent_failures=True,retry_next_seed=True,
                       mode_seeds={'midpoint_lumo':17,'node_lumo':17,'midpoint_gap':25,'node_gap':25,'midpoint_alpha':5,'node_alpha':5},
                       gpu_slots={'5070':2,'4060':1},detect_high_loss_plateau=True)
            SEEDS=[5]
        if a.suite == 'alpha_r2_cv_staged':
            MODES=('product_alpha','node_alpha','product_r2','node_r2','midpoint_r2','midpoint_cv')
            GPUS={m:('4060' if m.startswith('midpoint_') else '5070') for m in MODES}
            cfg.update(suite='alpha_r2_cv_staged',independent_failures=True,retry_next_seed=True,
                       mode_seeds={m:(1 if m=='midpoint_cv' else 5) for m in MODES},
                       seed_fallback_order={m:([1,3,2,5,4] if m=='midpoint_cv' else [5,3,2,1,4]) for m in MODES},
                       gpu_slots={'5070':2,'4060':1},lr=.0005,detect_high_loss_plateau=True)
            SEEDS=[5]
        if a.suite == 'product_bypass_properties':
            MODES=tuple(f'{target}_{phase}' for phase in ('prefix','bypass150','bypass300') for target in ('homo','r2','alpha'))
            GPUS={m:('4060' if m.startswith('alpha_') else '5070') for m in MODES}
            cfg.update(suite='product_bypass_properties',independent_failures=True,
                       gpu_slots={'5070':2,'4060':1},lr=.001)
            SEEDS=[5]
        if a.suite == 'dual_scale_homo_alpha_mu':
            MODES=('dual_homo','dual_alpha','dual_mu')
            GPUS=dict(dual_homo='5070',dual_alpha='5070',dual_mu='4060')
            cfg.update(suite='dual_scale_homo_alpha_mu',independent_failures=True,retry_next_seed=True,
                       mode_seeds={'dual_homo':5,'dual_alpha':5,'dual_mu':3},
                       seed_fallback_order={'dual_homo':[5,3,2,1,4],'dual_alpha':[5,3,2,1,4],
                                            'dual_mu':[3,5,2,1,4]},
                       lr=.001,detect_high_loss_plateau=True)
            SEEDS=[5]
        if a.suite == 'dual_scale_r2_lumo_gap':
            MODES=('dual_r2','dual_lumo','dual_gap')
            GPUS=dict(dual_r2='5070',dual_lumo='5070',dual_gap='4060')
            cfg.update(suite='dual_scale_r2_lumo_gap',independent_failures=True,retry_next_seed=True,
                       mode_seeds={'dual_r2':5,'dual_lumo':16,'dual_gap':24},
                       seed_fallback_order={'dual_r2':[5,3,2,1,4], 'dual_lumo':[16,17,18,19], 'dual_gap':[24,25,26,27]},
                       gpu_slots={'5070':2,'4060':1},lr=.0005,detect_high_loss_plateau=True)
            SEEDS=[5]
        if a.smoke:
            cfg.update(epochs=2, batch_size=8, num_train=32, num_valid=16,
                       num_test=16, eval_train=16, diagnostic_every=1, smoke=True)
        root.mkdir(parents=True)
        state = new_group(0)
        if a.suite == 'softsign_lumo_gap_r2' and not a.smoke:
            state['workers']['softsign_gap']['seed']=7
        atomic_json(root/'config.json', cfg)
        atomic_json(root/'seed_evidence.json', dict(order=SEEDS, reasons={
            '5': 'Hybrid(7,1) reached epoch 819 without collapse (20261116_autoretry RTX5070).',
            '3': 'Hybrid(7,4) completed 1000, final val 26.2776; original internal (4,4) also completed.',
            '2': 'Hybrid(7,4) completed 1000, final val 26.6971.',
            'excluded_4': 'Good completed (7,4), but failed in the recent (7,1) comparison.'}))
        if a.suite == 'lumo_gap_mu_queued':
            atomic_json(root/'seed_evidence.json', dict(mode_seeds=cfg['mode_seeds'], reasons={
                'lumo_16':'Prior residual-tanh LUMO run completed 1000 epochs.',
                'gap_24':'Prior residual-tanh gap run completed 1000 epochs.',
                'mu_3':'Prior softsign mu run completed 1000 epochs.',
                'limitation':'Prior successes used different pairwise interactions; seed stability is not guaranteed.'}))
        if a.suite == 'alpha_r2_cv_staged':
            atomic_json(root/'seed_evidence.json',dict(mode_seeds=cfg['mode_seeds'],fallback_order=cfg['seed_fallback_order'],reasons={
                'alpha_5':'Midpoint alpha completed 1000 epochs.',
                'r2_5':'Residual-tanh R2 completed 1000 epochs.',
                'cv_1':'Softsign Cv completed 1000 epochs.',
                'limitation':'Successes used different interactions; fallback seeds are candidates, not guaranteed successes.'}))
        if a.suite == 'dual_scale_homo_alpha_mu':
            atomic_json(root/'seed_evidence.json',dict(mode_seeds=cfg['mode_seeds'],fallback_order=cfg['seed_fallback_order'],reasons={
                'homo_5':'Earlier learnable-tanh and node-conditioned HOMO runs completed.',
                'alpha_5':'Earlier midpoint, product and node-conditioned alpha runs completed.',
                'mu_3':'Earlier midpoint and node-conditioned mu runs completed.',
                'limitation':'Prior successes used other interaction functions and do not guarantee stability.'}))
    if cfg.get('suite') == 'isolation':
        MODES=('egnn8','isolated','bypass300')
        GPUS=dict(egnn8='5070',isolated='5070',bypass300='4060')
    if cfg.get('suite') == 'branch200':
        MODES=('normal','isolated200','bypass200')
        GPUS=dict(normal='5070',isolated200='5070',bypass200='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'bypass_sweep':
        MODES=('bypass100','bypass200','bypass300')
        GPUS=dict(bypass100='5070',bypass200='5070',bypass300='4060')
        SEEDS=[5]
        if cfg['epochs']!=2:
            from branch200_study import SOURCE
            for cut in (100,200,300):
                if not SOURCE.with_name(f'epoch_{cut}.pt').is_file():
                    raise FileNotFoundError(f'Missing shared-run checkpoint for epoch {cut}')
    if cfg.get('suite') == 'bypass_early':
        MODES=('bypass25','bypass50','bypass100')
        GPUS=dict(bypass25='5070',bypass50='5070',bypass100='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'bypass_late':
        MODES=('bypass150','bypass200','bypass250')
        GPUS=dict(bypass150='5070',bypass200='5070',bypass250='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'scale_abd':
        MODES=('baseline','learned','scaled')
        GPUS=dict(baseline='5070',learned='4060',scaled='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'dense_symasym':
        MODES=('dense5','dense3','dense2')
        GPUS=dict(dense5='5070',dense3='5070',dense2='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'dense_activations':
        MODES=('pairwise_tanh','pairwise_softsign','dense_tanh')
        GPUS=dict(pairwise_tanh='5070',pairwise_softsign='5070',dense_tanh='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'dense_corrected_attention':
        MODES=('dense_corrected_softsign_a','dense_corrected_softsign_b','dense_corrected_tanh')
        GPUS=dict(dense_corrected_softsign_a='5070', dense_corrected_softsign_b='5070',
                  dense_corrected_tanh='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'dense_component_ablation':
        MODES=('dense_softsign_symmetric_only',
               'dense_softsign_antisymmetric_only',
               'dense_centered_tanh_difference')
        GPUS=dict(dense_softsign_symmetric_only='5070',
                  dense_softsign_antisymmetric_only='5070',
                  dense_centered_tanh_difference='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'pairwise_signed_gates':
        MODES=('pairwise_tanh','pairwise_centered_tanh','pairwise_softsign')
        GPUS=dict(pairwise_tanh='5070', pairwise_centered_tanh='5070',
                  pairwise_softsign='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'pairwise_residual_tanh_k':
        MODES=('pairwise_tanh_fixed_k1', 'pairwise_tanh_learnable_k',
               'pairwise_softsign')
        GPUS=dict(pairwise_tanh_fixed_k1='5070',
                  pairwise_tanh_learnable_k='5070',
                  pairwise_softsign='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'dense_egnn_push':
        MODES=('dense_push_edge_softsign', 'dense_push_edge_tanh',
               'dense_push_global_tanh')
        GPUS=dict(dense_push_edge_softsign='5070',
                  dense_push_edge_tanh='5070',
                  dense_push_global_tanh='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'pairwise_alpha':
        MODES=('pairwise_tanh_learnable_k','pairwise_softsign_learnable_k','pairwise_softsign')
        GPUS=dict(pairwise_tanh_learnable_k='5070',pairwise_softsign_learnable_k='5070',pairwise_softsign='4060')
        SEEDS=[5,3,2]
    if cfg.get('suite') == 'alpha_baseline_comparison':
        MODES=('pairwise_softsign_learnable_k','pairwise_tanh_learnable_k','baseline')
        GPUS=dict(pairwise_softsign_learnable_k='5070',pairwise_tanh_learnable_k='5070',baseline='4060')
        SEEDS=cfg.get('seed_order',[5,3,2])
    if cfg.get('suite') == 'softsign_multitarget':
        MODES=('softsign_lumo','softsign_mu','softsign_gap')
        GPUS=dict(softsign_lumo='5070',softsign_mu='5070',softsign_gap='4060')
        SEEDS=cfg['seed_order']
    if cfg.get('suite') == 'softsign_multitarget_cv':
        MODES=('softsign_lumo','softsign_cv','softsign_gap')
        GPUS=dict(softsign_lumo='5070',softsign_cv='5070',softsign_gap='4060')
        SEEDS=[1]
    if cfg.get('suite') == 'softsign_lumo_gap_G_stable':
        MODES=('softsign_lumo','softsign_gap','softsign_G')
        GPUS=dict(softsign_lumo='5070',softsign_gap='5070',softsign_G='4060')
        SEEDS=[cfg['starting_seed']]
    if cfg.get('suite') == 'softsign_lumo_gap_r2':
        MODES=('softsign_lumo','softsign_gap','softsign_r2')
        GPUS=dict(softsign_lumo='5070',softsign_gap='5070',softsign_r2='4060')
        SEEDS=[cfg['starting_seed']]
    if cfg.get('suite') == 'tanh_lumo_gap_r2':
        MODES=('tanh_lumo','tanh_gap','tanh_r2')
        GPUS=dict(tanh_lumo='5070',tanh_gap='5070',tanh_r2='4060')
        SEEDS=[cfg['starting_seed']]
        if a.add_u or 'tanh_U' in state['workers']:
            MODES=MODES+('tanh_U',)
            GPUS['tanh_U']='4060'
    if cfg.get('suite') == 'tanh_energies_r2':
        MODES=('tanh_U','tanh_U0','tanh_zpve','tanh_r2')
        GPUS=dict(tanh_U='5070',tanh_U0='5070',tanh_zpve='5070',tanh_r2='4060')
        SEEDS=[cfg['starting_seed']]
    if cfg.get('suite') == 'homo_antisym_four':
        MODES=('ordered_antisym','odd_bottleneck','symmetric_only','annealed_k')
        GPUS=dict(ordered_antisym='5070',odd_bottleneck='5070',symmetric_only='4060',annealed_k='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'homo_symmetric_staged':
        MODES=('symmetric_product','symmetric_gated','symmetric_midpoint','pair_node_conditioned')
        GPUS={mode:'5070' for mode in MODES}
        SEEDS=[5]
    if cfg.get('suite') == 'homo_matched_k':
        MODES=('matched_learned_k','matched_zero_k','matched_freeze150')
        GPUS=dict(matched_learned_k='5070',matched_zero_k='5070',matched_freeze150='4060')
        SEEDS=[3]
        GPUS=apply_gpu_routing(GPUS, root/'gpu_routing.json')
    if cfg.get('suite') == 'lumo_gap_pair_variants':
        MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap')
        GPUS=dict(midpoint_lumo='5070',node_lumo='5070',midpoint_gap='5070',node_gap='4060')
        SEEDS=[cfg['starting_seed']]
    if cfg.get('suite') == 'lumo_gap_mu_queued':
        MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap','midpoint_mu','node_mu')
        GPUS={m:('4060' if m.endswith('_mu') else '5070') for m in MODES}
        SEEDS=[5]
    if cfg.get('suite') == 'lumo_gap_alpha_retry':
        MODES=('midpoint_lumo','node_lumo','midpoint_gap','node_gap','midpoint_alpha','node_alpha')
        GPUS={m:('4060' if m.endswith('_alpha') else '5070') for m in MODES}
        SEEDS=[5]
    if cfg.get('suite') == 'alpha_r2_cv_staged':
        MODES=('product_alpha','node_alpha','product_r2','node_r2','midpoint_r2','midpoint_cv')
        GPUS={m:('4060' if m.startswith('midpoint_') else '5070') for m in MODES}
        SEEDS=[5]
    if cfg.get('suite') == 'product_bypass_properties':
        MODES=tuple(f'{target}_{phase}' for phase in ('prefix','bypass150','bypass300') for target in ('homo','r2','alpha'))
        GPUS={m:('4060' if m.startswith('alpha_') else '5070') for m in MODES}
        SEEDS=[5]
    if cfg.get('suite') == 'dual_scale_homo_alpha_mu':
        MODES=('dual_homo','dual_alpha','dual_mu')
        GPUS=dict(dual_homo='5070',dual_alpha='5070',dual_mu='4060')
        SEEDS=[5]
    if cfg.get('suite') == 'dual_scale_r2_lumo_gap':
        MODES=('dual_r2','dual_lumo','dual_gap')
        GPUS=dict(dual_r2='5070',dual_lumo='5070',dual_gap='4060')
        SEEDS=[5]
    lock = root/'controller.json'
    if lock.exists() and alive(json.loads(lock.read_text())):
        raise RuntimeError('Controller is already running.')
    for f in root.glob('seed_*/*/controller.json'):
        if alive(json.loads(f.read_text())):
            raise RuntimeError(f'Worker is still running: {f.parent}. Pause before resume.')
    if a.add_u:
        if not a.resume or cfg.get('suite') != 'tanh_lumo_gap_r2':
            raise ValueError('--add-u requires resuming the paused tanh LUMO/gap/R2 study.')
        if 'tanh_U' not in state['workers']:
            state['workers']['tanh_U']=dict(attempt=1,status='ready',seed=5)
            state['failures']['tanh_U']=0
            state['events'].append(dict(mode='tanh_U',event='added_U',seed=5,time=time.time()))
            atomic_json(root/'state.json',state)
    status = 'running'
    active = {}
    root.joinpath('pause.request').unlink(missing_ok=True)
    signal.signal(signal.SIGINT, lambda *_: root.joinpath('pause.request').touch())

    def persist():
        atomic_json(root/'state.json', state)
        atomic_json(lock, dict(pid=os.getpid(), created=psutil.Process().create_time(),
                              running=status == 'running', status=status,
                              seed=None if cfg.get('mode_seeds') else SEEDS[state['seed_index']]))

    def launch(mode):
        folder = configure_worker(root, state, cfg, mode)
        folder.joinpath('pause.request').unlink(missing_ok=True)
        logfile = folder/'console.log'
        size = logfile.stat().st_size if logfile.exists() else 0
        gpu = 'cpu' if cfg['cpu'] else GPUS[mode]
        command = [sys.executable, '-u', str(ROOT/'EGNN/triplet_worker.py'), '--root', str(folder), '--gpu', gpu]
        with logfile.open('a', encoding='utf-8') as out:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        reader = logfile.open(encoding='utf-8', errors='replace'); reader.seek(size)
        active[mode] = (proc, reader, folder)
        state['workers'][mode].update(status='running', pid=proc.pid, created=psutil.Process(proc.pid).create_time())
        persist()
        run_seed=seed_for_worker(cfg, state, mode)
        print(f"RTX {GPUS[mode]} | {mode} | Seed {run_seed} | Attempt {state['workers'][mode]['attempt']} | PID {proc.pid}", flush=True)

    persist()
    try:
        snapshot = root/'source_snapshot'; snapshot.mkdir(exist_ok=True)
        for name in ['triplet_experiments.py', 'triplet_worker.py', 'pairwise_mechanism_study.py',
                     'branch200_study.py', 'bypass_early_study.py', 'isolation_study.py', 'qm9/models_pairwise.py', 'qm9/learned_frames.py', 'qm9/frame_candidates.py']:
            dest = snapshot/name.replace('/', '_')
            if not dest.exists():
                shutil.copy2(ROOT/'EGNN'/name, dest)
        if cfg.get('suite') in ('bypass_early','bypass_late'):
            from bypass_early_study import prepare_independent_runs
            prepare_independent_runs(root, cfg)
        # Prepare once, before concurrent workers. Reuse an existing cache when
        # available; the preprocessing function validates its full fingerprint.
        if not (root/'frames.pt').exists() and cfg['num_train'] == -1:
            candidates = sorted((ROOT/'qm9/experiments/mechanism_focused').rglob('frames.pt'))
            if candidates:
                shutil.copy2(candidates[0], root/'frames.pt')
        from pairwise_mechanism_study import Study
        Study(root, dict(cfg, frame_cache=str(root/'frames.pt')), 'cpu')
        if cfg.get('suite') in ('branch200','bypass_sweep') and cfg['epochs']==2:
            from branch200_study import prepare_smoke_prefix
            prepare_smoke_prefix(root,cfg)
        while True:
            paused = (root/'pause.request').exists()
            if not paused and not state['pending_switch']:
                for mode, w in state['workers'].items():
                    if cfg.get('suite') == 'product_bypass_properties':
                        target=mode.split('_',1)[0]
                        dependencies=([f'{target}_prefix'] if '_bypass' in mode else [])
                        if mode.endswith('bypass300'):
                            dependencies += [f'{t}_bypass150' for t in ('homo','r2','alpha')]
                        if any(state['workers'][m]['status'] != 'completed' for m in dependencies):
                            continue
                    if cfg.get('suite') == 'alpha_r2_cv_staged':
                        dependencies = (('product_alpha','node_alpha') if mode in ('product_r2','node_r2')
                                        else ('midpoint_r2',) if mode == 'midpoint_cv' else ())
                        if any(state['workers'][m]['status'] != 'completed' for m in dependencies):
                            continue
                    if cfg.get('suite') == 'homo_symmetric_staged' and mode in ('symmetric_midpoint','pair_node_conditioned'):
                        if not all(state['workers'][m]['status']=='completed' for m in ('symmetric_product','symmetric_gated')):
                            continue
                    if mode not in active and w['status'] in ('ready', 'paused', 'running'):
                        if not gpu_slot_available(mode, active, GPUS, cfg.get('gpu_slots', {})):
                            continue
                        launch(mode)
            for mode, (proc, reader, folder) in list(active.items()):
                if paused or state['pending_switch']:
                    (folder/'pause.request').touch()
                for line in reader:
                    if line.strip():
                        print(f'RTX {GPUS[mode]} | {line.rstrip()}', flush=True)
                code = proc.poll()
                if code is None:
                    continue
                reader.close(); del active[mode]
                w = state['workers'][mode]
                if code == 2:
                    state['failures'][mode] += 1
                    state['events'].append(dict(mode=mode, attempt=w['attempt'], event='numerical_failure', time=time.time()))
                    w['status'] = 'failed'
                    if cfg.get('retry_next_seed', False):
                        old_seed=seed_for_worker(cfg,state,mode)
                        next_seed=next_retry_seed(cfg,mode,old_seed)
                        w.update(seed=next_seed, attempt=1, status='ready')
                        print(f'{mode}: numerical failure on seed {old_seed}; starting seed {next_seed}.', flush=True)
                    elif cfg.get('independent_failures', False):
                        # Keep the remaining conditions alive. Give this
                        # condition one clean retry from initialization, then
                        # retain its explicit failure record without changing
                        # another model's seed, checkpoint, or GPU process.
                        if state['failures'][mode] < 2:
                            w.update(attempt=w['attempt']+1, status='ready')
                            print(f'{mode}: retrying independently from initialization with the same seed.', flush=True)
                    else:
                        state['pending_switch'] = switch_required(state['failures'])
                    if not cfg.get('independent_failures', False) and not state['pending_switch']:
                        w.update(attempt=w['attempt']+1, status='ready')
                        print(f'{mode}: retrying from initialization with SAME seed.', flush=True)
                elif code == 75:
                    w['status'] = 'paused'
                elif code == 0:
                    w['status'] = 'completed'
                else:
                    if cfg.get('independent_failures', False):
                        w['status'] = 'error'
                        state['events'].append(dict(mode=mode, attempt=w['attempt'],
                                                    event='worker_error', exit_code=code,
                                                    time=time.time()))
                        print(f'{mode}: worker exited {code}; recording error and allowing independent conditions to continue.', flush=True)
                    else:
                        w['status'] = 'error'
                        raise RuntimeError(f'{mode} exited {code}; inspect {folder / "console.log"}. No seed retry for software errors.')
                persist()
            if not active:
                if paused:
                    status = 'paused'; break
                if cfg.get('suite') == 'product_bypass_properties' and any(w['status'] in ('failed','error') for w in state['workers'].values()):
                    status='stage_error'
                    print('A required run failed; dependent runs remain queued.',flush=True)
                    break
                if cfg.get('suite') == 'alpha_r2_cv_staged' and any(state['workers'][m]['status']=='error' for m in ('product_alpha','node_alpha','midpoint_r2')):
                    status='stage_error'
                    print('A prerequisite has a software error; dependent runs remain queued.',flush=True)
                    break
                if cfg.get('suite') == 'homo_symmetric_staged' and any(state['workers'][m]['status'] in ('failed','error') for m in ('symmetric_product','symmetric_gated')):
                    status = 'stage1_failed'
                    print('First stage failed; second stage will not start.', flush=True)
                    break
                if state['pending_switch']:
                    atomic_json(root/f"seed_{SEEDS[state['seed_index']]}"/'attempt_summary.json', state)
                    if state['seed_index']+1 >= len(SEEDS):
                        status = 'seeds_exhausted'; break
                    state = new_group(state['seed_index']+1)
                    print(f"Failure threshold reached. Restarting ALL THREE on seed {SEEDS[state['seed_index']]}", flush=True)
                    persist()
                elif all(w['status'] in ('completed', 'failed', 'error', 'cancelled') for w in state['workers'].values()):
                    status = 'completed'; break
            if (not cfg.get('independent_failures', False)
                    and any(w['status'] == 'error' for w in state['workers'].values())):
                raise RuntimeError('A worker has a software error; inspect its console.log before resuming.')
            time.sleep(1)
    except (InterruptedError,):
        status = 'paused'
    except Exception:
        from qm9.frame_candidates import FramePrecomputePaused
        if isinstance(sys.exc_info()[1], FramePrecomputePaused):
            status = 'paused'
        else:
            status = 'error'; raise
    finally:
        for proc, reader, folder in active.values():
            (folder/'pause.request').touch()
            reader.close()
        persist()
    print(f'Triplet study {status}. Results: {root}', flush=True)
    return 0 if status == 'completed' else 75 if status == 'paused' else 1


if __name__ == '__main__':
    raise SystemExit(main())
