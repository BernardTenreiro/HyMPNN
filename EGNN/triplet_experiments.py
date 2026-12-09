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
        return state['workers'][mode].get('seed', cfg.get('starting_seed', 1))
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
        if cfg.get('suite') in ('softsign_multitarget','softsign_multitarget_cv','softsign_lumo_gap_G_stable','softsign_lumo_gap_r2','tanh_lumo_gap_r2'):
            target={'softsign_lumo':'lumo','softsign_gap':'gap','softsign_mu':'mu','softsign_cv':'Cv','softsign_G':'G','softsign_r2':'r2','tanh_lumo':'lumo','tanh_gap':'gap','tanh_r2':'r2'}[mode]
            worker_cfg.update(target=target, lr=0.001 if target in ('lumo','gap') else 0.0005)
        atomic_json(path, worker_cfg)
    return folder


def main():
    global MODES, GPUS, SEEDS
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--pause-existing', action='store_true')
    p.add_argument('--independent-failures', action='store_true',
                   help='Let unaffected workers finish when one worker fails or errors.')
    p.add_argument('--suite', choices=['original','isolation','branch200','bypass_sweep','bypass_early','bypass_late','scale_abd','dense_symasym','dense_activations','dense_corrected_attention','dense_component_ablation','pairwise_signed_gates','pairwise_residual_tanh_k','dense_egnn_push','pairwise_alpha','alpha_baseline_comparison','softsign_multitarget','softsign_multitarget_cv','softsign_lumo_gap_G_stable','softsign_lumo_gap_r2','tanh_lumo_gap_r2'], default='original')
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
    lock = root/'controller.json'
    if lock.exists() and alive(json.loads(lock.read_text())):
        raise RuntimeError('Controller is already running.')
    for f in root.glob('seed_*/*/controller.json'):
        if alive(json.loads(f.read_text())):
            raise RuntimeError(f'Worker is still running: {f.parent}. Pause before resume.')
    status = 'running'
    active = {}
    root.joinpath('pause.request').unlink(missing_ok=True)
    signal.signal(signal.SIGINT, lambda *_: root.joinpath('pause.request').touch())

    def persist():
        atomic_json(root/'state.json', state)
        atomic_json(lock, dict(pid=os.getpid(), created=psutil.Process().create_time(),
                              running=status == 'running', status=status,
                              seed=SEEDS[state['seed_index']]))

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
                    if mode not in active and w['status'] in ('ready', 'paused', 'running'):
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
                        next_seed=max(old_seed+1,cfg.get('first_fallback_seed',old_seed+1))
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
