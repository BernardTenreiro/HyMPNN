from qm9 import dataset
from qm9.models_pairwise import EGNN, HybridEGNN
from qm9.models_pairwise import (
    precompute_molecule_colorings,
    assemble_batch_sparse_edges,
)
import torch
from torch import nn, optim
import argparse
from qm9 import utils as qm9_utils
import utils
import json
import time
import random
import math
import numpy as np
from qm9.training_runtime import TrainingRuntime, atomic_json, report_steps, select_training_device, seed_loss_status
from qm9.loss_diagnostics import LossSpikeDiagnostics

# ============================================================================
# Example runs
# ============================================================================

# Pause: press Ctrl+C once to finish the current epoch and save checkpoint.pt.
# Resume: rerun the SAME command with --resume appended (same epoch budget).
# For a PowerShell sweep, use its pause.request file and -Resume option instead.
# Sparse stages always use Vizing coloring, top-K mean mass-product/distance
# scoring, ascending order, and tail repetition.
FRAME_ORDERING = 'top_k_asc'
FRAME_SCORING = 'mass_product_distance_mean'
# Losses print at four evenly spaced points per split across the full model run.
# Use the standard splits by default, or append:
# --num_train 10000 --num_valid 1000 --num_test 1000
# Regenerate previously truncated processed data once with --rebuild_dataset.

# Baseline training run
# python -u EGNN/main_qm9_pairwise.py --num_workers 0 --lr 1e-3 --property homo --exp_name standard --epochs 1000 --batch_size 96

parser = argparse.ArgumentParser(description='QM9 Example')
parser.add_argument('--exp_name', type=str, default='exp_1')
parser.add_argument('--batch_size', type=int, default=96)
parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--no-cuda', action='store_true', default=False)
parser.add_argument('--gpu', choices=['5070', '4060'], default='5070',
                    help='GPU model to use (default: 5070); --no-cuda forces CPU.')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--log_interval', type=int, default=20,
                    help='Legacy option; at most four loss reports per split per run.')
parser.add_argument('--resume', action='store_true', help='Resume this experiment checkpoint.')
parser.add_argument('--pause_file', default='', help='Pause after the current epoch when this file exists.')
parser.add_argument('--progress_events', action='store_true', help='Progress events for PowerShell.')
parser.add_argument('--require_gpu', action='store_true', help='Fail instead of falling back to CPU.')
parser.add_argument('--seed_loss_stopping', action='store_true', help='Stop failed seeds on a rise/plateau near one or nonfinite loss.')
parser.add_argument('--stable_epochs', type=int, default=5)
parser.add_argument('--zero_threshold', type=float, default=0.05, help='Legacy option; no near-zero stopping.')
parser.add_argument('--one_target', type=float, default=1.0)
parser.add_argument('--one_tolerance', type=float, default=0.05)
parser.add_argument('--test_interval', type=int, default=1)
parser.add_argument('--outf', type=str, default='qm9/logs')
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--nf', type=int, default=128)
parser.add_argument('--nf_sparse', type=int, default=128)
parser.add_argument('--attention', type=int, default=1)
parser.add_argument('--n_layers', type=int, default=10,
                    help='Number of layers. For HybridEGNN, total = n_standard_layers + n_pairwise_layers.')
parser.add_argument('--property', type=str, default='homo')
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--num_train', '--num-train', type=int, default=-1,
                    help='First N training samples; -1 uses the standard 100000.')
parser.add_argument('--num_valid', '--num-valid', type=int, default=-1,
                    help='First N validation samples; -1 uses the standard 17748.')
parser.add_argument('--num_test', '--num-test', type=int, default=-1,
                    help='First N test samples; -1 uses the standard 13083.')
parser.add_argument('--rebuild_dataset', action='store_true',
                    help='Regenerate processed QM9 files with full standard splits.')
parser.add_argument('--charge_power', type=int, default=2)
parser.add_argument('--dataset_paper', type=str, default='cormorant')
parser.add_argument('--node_attr', type=int, default=0)
parser.add_argument('--weight_decay', type=float, default=1e-16)
parser.add_argument('--diagnose_loss_spikes', action='store_true',
                    help='Save initialization and batch-level gradient/weight reports on loss spikes.')
parser.add_argument('--spike_threshold', type=float, default=0.9,
                    help='Trigger at this normalized L1 loss (all splits).')
parser.add_argument('--spike_factor', type=float, default=3.0,
                    help='Also trigger above this multiple of split-local loss EMA after 10 batches.')
parser.add_argument('--spike_cooldown', type=int, default=100,
                    help='Minimum batches between reports in each split; nonfinite loss bypasses this.')
parser.add_argument('--spike_max_reports', type=int, default=20,
                    help='Maximum spike reports per process, across all splits.')
 
# --- Model selection ---
parser.add_argument(
    '--pairwise_layer_type',
    type=str,
    default='sym_asym',
    choices=['sym_asym', 'sym_asym_bottleneck', 'sym_asym_split',
             'egcl'],
    help='Pairwise update type. The bottleneck variants keep the standard hidden width '
         'and use nf_sparse as their pairwise MLP hidden width; split uses s for delta_s '
         'and |h_i-h_j| for the asymmetric gate.')
parser.add_argument('--hybrid', action='store_true', default=False,
                    help='Use HybridEGNN (standard EGNN layers then pairwise layers)')
parser.add_argument('--n_standard_layers', type=int, default=5,
                    help='HybridEGNN only: number of standard EGNN layers.')
parser.add_argument('--n_pairwise_layers', type=int, default=5,
                    help='HybridEGNN only: number of pairwise layers.')
 
# --- Frame scheduling ---
 
# --- Data fraction (suggestion #5) ---
parser.add_argument('--train_fraction', type=float, default=1.0,
                    help='Fraction of training data to use (0.0-1.0). '
                         'Use less data for quick comparison experiments.')
 
args = parser.parse_args()
if args.stable_epochs < 1 or args.one_tolerance < 0:
    parser.error('--stable_epochs must be positive and --one_tolerance non-negative.')
if args.epochs < 1 or args.test_interval < 1:
    parser.error('--epochs and --test_interval must be positive.')
if (not math.isfinite(args.spike_threshold) or args.spike_threshold <= 0
        or not math.isfinite(args.spike_factor) or args.spike_factor <= 1
        or args.spike_cooldown < 1 or args.spike_max_reports < 1):
    parser.error('Spike threshold must be positive and finite, factor > 1 and finite, '
                 'and cooldown/max_reports positive integers.')
if any(n != -1 and n < 1 for n in (args.num_train, args.num_valid, args.num_test)):
    parser.error('Sample limits must be -1 (standard split) or positive.')
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

try:
    device = select_training_device(args.gpu, args.no_cuda)
except ValueError as error:
    parser.error(str(error))
args.cuda = device.type == 'cuda'
if args.require_gpu and not args.cuda:
    parser.error('CUDA is required for this run but no GPU was selected.')
device_name = torch.cuda.get_device_name(device) if args.cuda else 'CPU'
print(f'Training device: {device} ({device_name})', flush=True)
dtype = torch.float32
 
utils.makedir(args.outf)
utils.makedir(args.outf + '/' + args.exp_name)
 
runtime = TrainingRuntime(args)
if args.resume and not runtime.path.is_file():
    parser.error(f'No checkpoint found: {runtime.path}')
dataloaders, charge_scale = dataset.retrieve_dataloaders(
    args.batch_size, args.num_workers, num_train=args.num_train,
    num_valid=args.num_valid, num_test=args.num_test,
    rebuild_dataset=args.rebuild_dataset)
print('QM9 split sizes: ' + ', '.join(
    f'{split}={len(loader.dataset)}' for split, loader in dataloaders.items()))
 
# --- Suggestion #5: optionally use less training data ---
if args.train_fraction < 1.0:
    train_dataset = dataloaders['train'].dataset
    n_total = len(train_dataset)
    n_use = max(1, int(n_total * args.train_fraction))
    subset_indices = list(range(n_use))
    train_subset = torch.utils.data.Subset(train_dataset, subset_indices)
    dataloaders['train'] = torch.utils.data.DataLoader(
        train_subset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, drop_last=False)
    print(f"Using {n_use}/{n_total} training samples ({args.train_fraction*100:.0f}%)")
 
meann, mad = qm9_utils.compute_mean_mad(dataloaders, args.property)
 
# --- Model creation ---
# Hybrid schedules cover standard and pairwise layers so forward() can
# index pairwise edges at n_standard_layers + i.
if args.hybrid:
    n_sparse_layers = args.n_standard_layers + args.n_pairwise_layers
    sparse_active_start = args.n_standard_layers
    sparse_active_layers = args.n_pairwise_layers
else:
    n_sparse_layers = 0
    sparse_active_start = 0
    sparse_active_layers = 0
 
# A hybrid with zero pairwise layers is dense-only and needs no schedule.
needs_sparse_schedule = args.hybrid and sparse_active_layers > 0
 
if args.hybrid:
    pairwise_nf = args.nf_sparse if args.nf_sparse is not None else args.nf

    model = HybridEGNN(
        in_node_nf=15,
        in_edge_nf=0,
        hidden_nf=args.nf,
        pairwise_nf=pairwise_nf,
        device=device,
        n_standard_layers=args.n_standard_layers,
        n_pairwise_layers=args.n_pairwise_layers,
        coords_weight=1.0,
        attention=args.attention,
        node_attr=args.node_attr,
        pairwise_layer_type=args.pairwise_layer_type)

    model_name = 'HybridEGNN'

    hidden_nf_used = args.nf
    print(f"Model: HybridEGNN | standard_layers={args.n_standard_layers} | "
      f"pairwise_layer_type={args.pairwise_layer_type} | "
      f"pairwise_layers={args.n_pairwise_layers} | total={n_sparse_layers} | "
      f"schedule={FRAME_ORDERING}/{FRAME_SCORING} | "
      f"hidden_nf={args.nf} | pairwise_nf={pairwise_nf} | "
      "coloring=vizing")
 
else:
    model = EGNN(
        in_node_nf=15, in_edge_nf=0, hidden_nf=args.nf, device=device,
        n_layers=args.n_layers, coords_weight=1.0,
        attention=args.attention, node_attr=args.node_attr)
    model_name = 'EGNN'
    hidden_nf_used = args.nf
    print(f"Model: EGNN (standard) | layers={args.n_layers}")
 
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {total_params:,} (trainable: {trainable_params:,})")
 
layer_info = {}
for name, module in model.named_modules():
    n = sum(p.numel() for p in module.parameters(recurse=False))
    if n > 0:
        layer_info[name] = n
print(f"Per-layer params: {json.dumps(layer_info, indent=2)}")
 
# --- Precompute fixed edge-coloring schedule ---
sparse_schedule = None
precompute_time = 0.0
if needs_sparse_schedule:
    t0 = time.time()
    print('Precomputing Vizing colorings and top-K mass-distance schedules...')
    sparse_schedule = precompute_molecule_colorings(
        dataloaders=dataloaders,
        n_layers=n_sparse_layers,
        active_layer_start=sparse_active_start,
    )
    precompute_time = time.time() - t0
    print(f"Schedule precompute time: {precompute_time:.2f}s")
 
optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
loss_l1 = nn.L1Loss()
diagnostics = None
 
 
def train(epoch, loader, partition='train'):
    res = {'loss': 0, 'counter': 0, 'loss_arr': [],
           'mae_sum': 0.0, 'mse_sum': 0.0, 'rel_mse_sum': 0.0}
 
    for i, data in enumerate(loader):
        if partition == 'train':
            model.train()
            optimizer.zero_grad()
        else:
            model.eval()
 
        batch_size, n_nodes, _ = data['positions'].size()
        atom_positions = data['positions'].view(batch_size * n_nodes, -1).to(device, dtype)
        atom_mask = data['atom_mask'].view(batch_size * n_nodes, -1).to(device, dtype)
        edge_mask = data['edge_mask'].to(device, dtype)
        one_hot = data['one_hot'].to(device, dtype)
        charges = data['charges'].to(device, dtype)
        nodes = qm9_utils.preprocess_input(one_hot, charges, args.charge_power, charge_scale, device)
        nodes = nodes.view(batch_size * n_nodes, -1)
        edges = qm9_utils.get_adj_matrix(n_nodes, batch_size, device)
        label = data[args.property].to(device, dtype)
 
        sparse_edges = None
        if needs_sparse_schedule and sparse_schedule is not None:
            assembly_kwargs = {
                'coloring_cache': sparse_schedule,
                'charges_batch': data['charges'],
                'atom_mask_batch': data['atom_mask'],
                'n_nodes': n_nodes,
                'n_layers': n_sparse_layers,
                'device': device,
            }
            assembly_kwargs['positions_batch'] = data['positions']
            sparse_edges = assemble_batch_sparse_edges(**assembly_kwargs)
 
        with torch.set_grad_enabled(partition == 'train'):
            pred = model(h0=nodes, x=atom_positions, edges=edges, edge_attr=None,
                         node_mask=atom_mask, edge_mask=edge_mask, n_nodes=n_nodes,
                         sparse_edges_per_layer=sparse_edges)
 
            if partition == 'train':
                loss = loss_l1(pred, (label - meann) / mad)
                event = diagnostics.observe(loss.item(), epoch=epoch, batch=i,
                                            partition=partition) if diagnostics else None
                loss.backward()
                if event is not None:
                    diagnostics.capture(event, optimizer, pred, (label - meann) / mad, data)
                optimizer.step()
                if event is not None:
                    diagnostics.finish(event)
                pred_real = mad * pred + meann
            else:
                pred_real = mad * pred + meann
                loss = loss_l1(pred_real, label)
                if diagnostics:
                    target = (label - meann) / mad
                    event = diagnostics.observe(loss_l1(pred, target).item(), epoch=epoch,
                                                batch=i, partition=partition)
                    if event is not None:
                        diagnostics.capture(event, optimizer, pred, target, data)
                        diagnostics.finish(event)
 
        res['loss'] += loss.item() * batch_size
        res['counter'] += batch_size
        res['loss_arr'].append(loss.item())
 
        with torch.no_grad():
            mae_val = torch.abs(pred_real - label).sum().item()
            mse_val = ((pred_real - label) ** 2).sum().item()
            denom = (label ** 2).sum().item() + 1e-10
            rel_mse_val = mse_val / denom
            res['mae_sum'] += mae_val
            res['mse_sum'] += mse_val
            res['rel_mse_sum'] += rel_mse_val * batch_size
 
        runtime.progress(epoch, partition, i + 1, len(loader))
 
    if partition == 'train':
        lr_scheduler.step()
 
    n = res['counter']
    return res['loss'] / n, res['mae_sum'] / n, res['mse_sum'] / n, res['rel_mse_sum'] / n
 
if __name__ == '__main__':
    arch_info = {
        'gpu': args.gpu,
        'device': str(device),
        'device_name': device_name,
        'model_name': model_name,
        'n_layers': args.n_layers,
        'hidden_nf': hidden_nf_used,
        'in_node_nf': 15,
        'in_edge_nf': 0,
        'attention': args.attention,
        'node_attr': args.node_attr,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'layer_params': layer_info,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'weight_decay': args.weight_decay,
        'property': args.property,
        'charge_power': args.charge_power,
        'dataset_paper': args.dataset_paper,
        'hybrid': args.hybrid,
        'frame_ordering': FRAME_ORDERING,
        'frame_scoring': FRAME_SCORING,
        'use_vizing_coloring': True,
        'train_fraction': args.train_fraction,
        'num_train': args.num_train,
        'num_valid': args.num_valid,
        'num_test': args.num_test,
        'split_sizes': {split: len(loader.dataset) for split, loader in dataloaders.items()},
    }

    if args.hybrid:
        arch_info['n_standard_layers'] = args.n_standard_layers
        arch_info['n_pairwise_layers'] = args.n_pairwise_layers
        arch_info['n_sparse_layers'] = n_sparse_layers

    if needs_sparse_schedule:
        arch_info['precompute_time'] = precompute_time
        arch_info['scheduled_molecules'] = len(sparse_schedule)

    with open(
        args.outf + '/' + args.exp_name + '/architecture.json',
        'w'
    ) as f:
        json.dump(arch_info, f, indent=4)


    # ============================================================
    # RESULTS STORAGE
    # ============================================================

    res = {
        'seed': args.seed,
        'stop_reason': None,
        'epochs': [],
        'losess': [],

        # Validation/test performance
        'test_mae': [],
        'test_mse': [],
        'test_rel_mse': [],

        'val_mae': [],
        'val_mse': [],
        'val_rel_mse': [],

        # Best validation/test performance
        'best_val': 1e10,
        'best_test': 1e10,
        'best_epoch': 0,
        'best_test_mae': 1e10,
        'best_test_mse': 1e10,
        'best_test_rel_mse': 1e10,

        # Training MSE
        'train_loss': [],
        'train_mse': [],
        'best_train_mse': 1e10,
        'best_train_mse_epoch': 0,
        'best_train_mse_time': 0.0,

        # Timing
        'train_time_total': 0.0,
        'train_time_per_epoch': [],
        'validation_time_total': 0.0,
        'test_time_total': 0.0,
        'total_time': 0.0,
    }

    if needs_sparse_schedule:
        res['precompute_time'] = precompute_time


    # ============================================================
    # SETTINGS
    # ============================================================

    # A new training MSE must improve by at least this amount
    # to be considered a new best.
    mse_tolerance = 0.00005


    # ============================================================
    # START TOTAL TIMER
    # ============================================================

    if args.cuda:
        torch.cuda.synchronize(device)

    start_epoch = 0
    if args.resume:
        start_epoch, res = runtime.restore(model, optimizer, lr_scheduler)
        if res.get('stop_reason') == 'converged_to_zero':
            res['stop_reason'] = None
        print(f'Resuming at epoch {start_epoch + 1}; checkpoint: {runtime.path}')
    else:
        runtime.save(model, optimizer, lr_scheduler, res, 0)
    if args.diagnose_loss_spikes:
        diagnostics = LossSpikeDiagnostics(
            model, runtime.path.parent / 'loss_diagnostics',
            threshold=args.spike_threshold, factor=args.spike_factor,
            cooldown=args.spike_cooldown, max_reports=args.spike_max_reports,
            metadata={'args': vars(args), 'target_mean': float(meann), 'target_mad': float(mad)},
            resumed=args.resume)
    atomic_json(runtime.path.parent / 'losess.json', res)
    elapsed_before_resume = res['total_time']
    total_start_time = time.time()
    evaluation_epochs = list(range(0, args.epochs, args.test_interval))
    if runtime.should_pause():
        print('Paused before training. Remove the pause file and resume with --resume.')
        raise SystemExit(75)


    # ============================================================
    # TRAINING LOOP
    # ============================================================

    stop_reason = res.get('stop_reason') if args.seed_loss_stopping else None
    for epoch in range(start_epoch, args.epochs) if not stop_reason else ():

        # --------------------------------------------------------
        # Training
        # --------------------------------------------------------

        if args.cuda:
            torch.cuda.synchronize(device)

        t0 = time.time()

        train_loss, train_mae, train_mse, train_rel_mse = train(
            epoch,
            dataloaders['train'],
            'train'
        )

        if args.cuda:
            torch.cuda.synchronize(device)

        epoch_train_time = time.time() - t0


        # --------------------------------------------------------
        # Record training timing
        # --------------------------------------------------------

        res['train_time_total'] += epoch_train_time

        res['train_time_per_epoch'].append(
            epoch_train_time
        )


        # --------------------------------------------------------
        # Store training MSE
        # --------------------------------------------------------

        res['train_loss'].append(train_loss)
        stop_reason = (seed_loss_status(res['train_loss'], args.stable_epochs, args.zero_threshold,
                                       args.one_target, args.one_tolerance) if args.seed_loss_stopping else None)
        res['stop_reason'] = stop_reason
        res['train_mse'].append(train_mse)


        # --------------------------------------------------------
        # Check for best training MSE
        # --------------------------------------------------------

        if train_mse < res['best_train_mse'] - mse_tolerance:

            res['best_train_mse'] = train_mse

            res['best_train_mse_epoch'] = epoch

            res['best_train_mse_time'] = (
                res['train_time_total']
            )


        # ========================================================
        # VALIDATION / TEST
        # ========================================================

        if not stop_reason and epoch % args.test_interval == 0:

            # ----------------------------------------------------
            # Validation
            # ----------------------------------------------------

            if args.cuda:
                torch.cuda.synchronize(device)

            t0 = time.time()

            val_loss, val_mae, val_mse, val_rel_mse = train(
                epoch,
                dataloaders['valid'],
                'valid'
            )

            if args.cuda:
                torch.cuda.synchronize(device)

            validation_time = time.time() - t0

            res['validation_time_total'] += validation_time


            # ----------------------------------------------------
            # Test
            # ----------------------------------------------------

            if args.cuda:
                torch.cuda.synchronize(device)

            t0 = time.time()

            test_loss, test_mae, test_mse, test_rel_mse = train(
                epoch,
                dataloaders['test'],
                'test'
            )

            if args.cuda:
                torch.cuda.synchronize(device)

            test_time = time.time() - t0

            res['test_time_total'] += test_time


            # ----------------------------------------------------
            # Store validation/test results
            # ----------------------------------------------------

            res['epochs'].append(epoch)

            res['losess'].append(test_loss)

            res['test_mae'].append(test_mae)
            res['test_mse'].append(test_mse)
            res['test_rel_mse'].append(test_rel_mse)

            res['val_mae'].append(val_mae)
            res['val_mse'].append(val_mse)
            res['val_rel_mse'].append(val_rel_mse)


            # ----------------------------------------------------
            # Best validation/test performance
            # ----------------------------------------------------

            if val_loss < res['best_val']:

                res['best_val'] = val_loss
                res['best_test'] = test_loss
                res['best_epoch'] = epoch

                res['best_test_mae'] = test_mae
                res['best_test_mse'] = test_mse
                res['best_test_rel_mse'] = test_rel_mse


        if args.cuda:
            torch.cuda.synchronize(device)
        res['total_time'] = elapsed_before_resume + time.time() - total_start_time

        epoch_summary = (f'Epoch {epoch + 1}/{args.epochs} | '
                         f'Train loss: {train_loss:.6f}')
        if not stop_reason and epoch % args.test_interval == 0:
            epoch_summary += (f' | Validation loss: {val_loss:.6f} | '
                              f'Test loss: {test_loss:.6f}')
        print(f"{epoch_summary} | Total runtime: {res['total_time']:.2f}s", flush=True)

        # Checkpoint is authoritative on resume; both writes use atomic replacement.
        runtime.save(model, optimizer, lr_scheduler, res, epoch + 1)
        atomic_json(runtime.path.parent / 'losess.json', res)
        if stop_reason:
            print(f'Seed {args.seed} stopped: {stop_reason}', flush=True)
            break
        if runtime.should_pause() and epoch + 1 < args.epochs:
            print(f'Paused after epoch {epoch + 1}. Resume this command with --resume.')
            raise SystemExit(75)

    print('Training complete.', flush=True)
    if diagnostics:
        diagnostics.close()
