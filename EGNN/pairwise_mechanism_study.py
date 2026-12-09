"""Controlled pairwise mechanism study. Independent of production trainers."""
import argparse, contextlib, hashlib, json, os, random, signal, sys, time, types
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from qm9 import dataset, utils
from qm9.models_pairwise import HybridEGNN, EGNN
from qm9.learned_frames import FrameSelector
from qm9.frame_candidates import precompute_frame_candidates, FramePrecomputePaused
from qm9.fast_batch import packed_dense_edges
from qm9.training_runtime import atomic_json, seed_loss_status, select_training_device

ROOT=Path(__file__).resolve().parents[1]
MODES=['baseline','learned','random','fixed','argmax','prune_100','prune_300']

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def same_state(a,b):
    if torch.is_tensor(a):return torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(same_state(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b

def save_pt(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def selector_forward(self,h,x,candidates,hard=True):
    if self.control_policy=='argmax':
        logits,valid=self._masked_logits(h,x,candidates)
        logits=torch.where(valid.any(-1,keepdim=True),logits,torch.zeros_like(logits))
        prob=torch.softmax(logits,dim=-1)*valid
        choice=prob.argmax(-1,keepdim=True)
        selected=torch.zeros_like(prob).scatter_(1,choice,1)*valid.any(-1,keepdim=True)
        self.last_probabilities=prob.detach()
        return selected-prob.detach()+prob if self.training else selected
    valid=candidates['frame_mask'].bool() & candidates['padded_pair_mask'].any(-1)
    prob=valid.to(h.dtype)/valid.sum(-1,keepdim=True).clamp_min(1)
    # Empty molecules must not cause multinomial to fail.
    safe=torch.where(valid.any(-1,keepdim=True),prob,torch.ones_like(prob))
    choice=torch.multinomial(safe,1) if self.control_policy=='random' else valid.long().argmax(-1,keepdim=True)
    selected=torch.zeros_like(prob).scatter_(1,choice,1)*valid.any(-1,keepdim=True)
    self.last_probabilities=prob.detach() if self.control_policy=='random' else selected.detach()
    return selected

@contextlib.contextmanager
def depth(model,value):
    old=model.n_pairwise_layers;model.n_pairwise_layers=value
    try:yield
    finally:model.n_pairwise_layers=old

class Study:
    def __init__(self,root,cfg,gpu):
        self.root=root;self.cfg=cfg;self.device=select_training_device(gpu,no_cuda=gpu=='cpu')
        if gpu!='cpu' and self.device.type!='cuda':raise RuntimeError('Requested GPU unavailable; refusing CPU fallback.')
        if self.device.type=='cuda':torch.cuda.set_device(self.device)
        torch.set_num_threads(2);seed_all(317)
        self.loaders,self.scale=dataset.retrieve_dataloaders(cfg['batch_size'],0,**{k:cfg[k] for k in ['num_train','num_valid','num_test']})
        for loader in self.loaders.values():loader.dataset.perm=None
        self.target=cfg.get('target','homo')
        self.mae_scale=1000.0 if self.target in ('homo','lumo','gap','G') else 1.0
        self.fitted_atom_reference=None
        if self.target=='G' and cfg.get('fit_G_atom_reference',False):
            # The local QM9 cache has zero G_thermo. Fit a deterministic
            # composition-only reference using training data exclusively.
            # Subtract from each split; MAEs are identical to adding the same
            # composition reference back to predictions and targets.
            species=torch.tensor([1,6,7,8,9])
            def counts(data):
                return (data['charges'].unsqueeze(-1)==species).sum(dim=1).to(torch.float64)
            train=self.loaders['train'].dataset.data
            coefficients=torch.linalg.lstsq(counts(train),train['G'].to(torch.float64).unsqueeze(-1),driver='gelsd').solution.squeeze(-1)
            for loader in self.loaders.values():
                data=loader.dataset.data
                data['G']=(data['G'].to(torch.float64)-counts(data)@coefficients).to(torch.float32)
            self.fitted_atom_reference=coefficients.tolist()
        self.mean,self.mad=[v.to(self.device) for v in utils.compute_mean_mad(self.loaders,self.target)]
        self.cache=precompute_frame_candidates(self.loaders,Path(cfg.get('frame_cache',root/'frames.pt')),max_frames=10,decomposition_method='round_robin_mass',pause_file=str(root/'pause.request'))
        atomic_json(root/'data_metadata.json',dict(cache=self.cache.metadata,target=self.target,mae_scale=self.mae_scale,target_mean=float(self.mean),target_mad=float(self.mad),fitted_G_atom_reference=self.fitted_atom_reference,device=str(self.device),
            split_sizes={k:len(v.dataset) for k,v in self.loaders.items()}))
        self.train_ids=np.sort(np.random.default_rng(317).choice(len(self.loaders['train'].dataset),min(cfg['eval_train'],len(self.loaders['train'].dataset)),replace=False))

    def loader(self,split,epoch=None,seed=0):
        ds=self.loaders[split].dataset
        if split=='train' and epoch is None:ds=Subset(ds,self.train_ids.tolist())
        # Independent CPU generator prevents routing RNG from changing minibatch order.
        g=torch.Generator().manual_seed(seed*100003+int(epoch or 0))
        return DataLoader(ds,batch_size=self.cfg['batch_size'],shuffle=epoch is not None,num_workers=0,collate_fn=self.loaders[split].collate_fn,generator=g)

    def batch(self,b,split):
        bs,n,_=b['positions'].shape;dev=self.device
        h=utils.preprocess_input(b['one_hot'].to(dev).float(),b['charges'].to(dev).float(),2,self.scale,dev).reshape(bs*n,-1)
        edges,em=packed_dense_edges(b['edge_mask'],n,dev)
        inp=(h,b['positions'].to(dev).float().reshape(-1,3),edges,None,b['atom_mask'].to(dev).float().reshape(-1,1),em,n)
        candidates=self.cache.assemble(b['_sample_index'],b['atom_mask'],n,dev,split,padded=True)
        return inp,candidates,b[self.target].to(dev).float()

    def model(self,seed,mode):
        seed_all(seed)
        m=HybridEGNN(in_node_nf=15,in_edge_nf=0,hidden_nf=128,pairwise_nf=64,device=self.device,
            n_standard_layers=7,n_pairwise_layers=self.cfg['pairwise_layers'],pairwise_layer_type='sym_asym_bottleneck',
            attention=1,node_attr=0,frame_selection='learned_gumbel_single',selector_hidden_nf=16,frame_temperature=1.,fast_path=True)
        if mode in ['random','fixed','argmax']:
            for module in m.modules():
                if isinstance(module,FrameSelector):
                    module.control_policy=mode;module.forward=types.MethodType(selector_forward,module)
        if mode=='baseline':m.n_pairwise_layers=0
        return m

    def validate_baseline(self,m):
        if (self.root/'baseline_equivalence.json').exists():return
        inputs,c,y=self.batch(next(iter(self.loader('valid'))),'valid')
        ref=EGNN(in_node_nf=15,in_edge_nf=0,hidden_nf=128,device=self.device,n_layers=m.n_standard_layers,attention=1,node_attr=0).eval()
        ref.load_state_dict({k:v for k,v in m.state_dict().items() if k in ref.state_dict()},strict=True)
        with torch.no_grad(),depth(m,0):
            m.eval();a=m(*inputs,frame_candidates=c);b=ref(*inputs)
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
        atomic_json(self.root/'baseline_equivalence.json',dict(max_prediction_difference=float((a-b).abs().max()),passed=True))

    def evaluate(self,m,split,output=None):
        torch.manual_seed(7317)  # Same evaluation routing for a given split on every call.
        m.eval();full=[];pruned=[];targets=[];ids=[];captured={};frame_counts=np.zeros(10,dtype=np.int64)
        hook=m.hidden_to_pairwise.register_forward_hook(lambda mod,i,o:captured.update(h=o))
        try:
            with torch.no_grad():
                for i,b in enumerate(self.loader(split)):
                    inp,c,y=self.batch(b,split);pred=m(*inp,frame_candidates=c);bs,n,_=b['positions'].shape
                    if self.cfg.get('record_frames'):
                        for weights in m.last_frame_weights:
                            frame_counts+=weights.sum(0).cpu().numpy().astype(np.int64)
                    z=m.node_dec(captured['h'])*inp[4];p=m.graph_dec(z.reshape(bs,n,-1).sum(1)).squeeze(1)
                    if i==0:
                        with depth(m,0):ref=m(*inp,frame_candidates=c)
                        # These are two independent CUDA forwards through
                        # scatter/reduction kernels.  The check guards the
                        # pruning implementation, not numerical bit identity;
                        # an absolute 1e-4 normalized tolerance safely admits
                        # harmless accumulation-order roundoff.
                        torch.testing.assert_close(p,ref,rtol=1e-4,atol=1e-4)
                    full.extend((pred*self.mad+self.mean).cpu().tolist());pruned.extend((p*self.mad+self.mean).cpu().tolist());targets.extend(y.cpu().tolist());ids.extend(b['_sample_index'].tolist())
        finally:hook.remove()
        full,pruned,target=map(np.asarray,(full,pruned,targets));delta=full-pruned;residual=target-pruned
        metrics=dict(full_mae=float(np.abs(full-target).mean()*self.mae_scale),pruned_mae=float(np.abs(pruned-target).mean()*self.mae_scale),
            full_mse=float(np.square(full-target).mean()),pruned_mse=float(np.square(pruned-target).mean()),
            correction_mae=float(np.abs(delta).mean()*self.mae_scale),fraction_helped=float((np.abs(full-target)<np.abs(pruned-target)).mean()),
            residual_correction_cosine=float(np.dot(delta,residual)/(np.linalg.norm(delta)*np.linalg.norm(residual)+1e-30)),n=len(target))
        if self.cfg.get('record_frames'):metrics['frame_counts']=frame_counts.tolist()
        if output:np.savez_compressed(output,sample_ids=ids,target=target,full=full,pruned=pruned)
        return metrics

    def gradients(self,m):
        # Fixed train batch. Includes selected-branch ST estimator used by production model.
        inp,c,y=self.batch(next(iter(self.loader('train'))),'train');target=(y-self.mean)/self.mad
        params=[p for name,p in m.named_parameters() if name.startswith('embedding.') or name.startswith('gcl_')]
        def grad():
            pred=m(*inp,frame_candidates=c);loss=(pred-target).abs().mean()
            # Some controlled ablations deliberately retain an inert module to
            # keep initialization/parameter layouts matched. Treat its absent
            # derivative as the mathematically correct zero in diagnostics.
            gs=torch.autograd.grad(loss,params,allow_unused=True)
            return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                              for p,g in zip(params,gs)]).detach().cpu()
        m.eval()
        with depth(m,0):g0=grad()
        g1=grad();m.train();samples=[]
        for k in range(4):
            torch.manual_seed(9141+k);samples.append(grad())
        samples=torch.stack(samples)
        cosine=float(torch.nn.functional.cosine_similarity(g0[None],g1[None]))
        return dict(pruned_norm=float(g0.norm()),full_eval_norm=float(g1.norm()),cosine=cosine,
            relative_difference=float((g1-g0).norm()/(g0.norm()+1e-30)),
            sampled_mean_cosine_to_pruned=float(torch.nn.functional.cosine_similarity(samples,g0[None],dim=1).mean()),
            sampled_mean_norm_ratio=float(samples.norm(dim=1).mean()/(g0.norm()+1e-30)),
            sampled_relative_variation=float((samples-samples.mean(0)).square().mean(0).sum().sqrt()/(samples.mean(0).norm()+1e-30)))

    def run(self,mode,seed):
        dest=self.root/f'seed_{seed}'/mode;self.active_dir=dest;dest.mkdir(parents=True,exist_ok=True);path=dest/'checkpoint.pt'
        m=self.model(seed,mode);opt=torch.optim.Adam(m.parameters(),lr=self.cfg['lr'],weight_decay=1e-16)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,self.cfg['epochs']);start=0;history=[];elapsed=0.;best=float('inf')
        shared={k:v for k,v in m.state_dict().items() if not k.startswith(('pairwise_','frame_selector_'))}
        digest=hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in shared.values())).hexdigest()
        atomic_json(dest/'initialization.json',dict(shared_sha256=digest,stored_parameters=sum(p.numel() for p in m.parameters()),baseline_parameters=sum(v.numel() for v in shared.values())))
        self.validate_baseline(m)
        source=path if path.exists() else None
        cut=int(mode.split('_')[1]) if mode.startswith('prune_') else None
        if not source and cut is not None:
            source=self.root/f'seed_{seed}'/'learned'/f'epoch_{cut}.pt'
            if not source.exists():
                atomic_json(dest/'status.json',dict(status='blocked',reason=f'Missing learned epoch {cut} checkpoint; learned seed may have failed.'));return
        if source:
            cp=torch.load(source,map_location='cpu',weights_only=False)
            assert cp['seed']==seed and cp['config']==self.cfg
            m.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);sched.load_state_dict(cp['scheduler'])
            assert all(torch.equal(v.cpu(),cp['model'][k].cpu()) for k,v in m.state_dict().items())
            assert sched.state_dict()==cp['scheduler']
            assert same_state(opt.state_dict(),cp['optimizer'])
            atomic_json(dest/'restore_verification.json',dict(source=str(source),epoch=cp['epoch'],model_exact=True,scheduler_exact=True,optimizer_exact=True,optimizer_state_entries=len(opt.state)))
            start=cp['epoch'];history=cp['history'];elapsed=cp['seconds'];best=cp['best_val']
            if source!=path:
                best=float('inf');atomic_json(dest/'branch_source.json',dict(path=str(source),epoch=start,inherited_seconds=elapsed))
        if cut is not None:m.n_pairwise_layers=0
        if path.exists() and ((history and history[-1].get('stop_reason')) or start>=self.cfg['epochs']):return
        def checkpoint(epoch):
            obj=dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),epoch=epoch,history=history,seconds=elapsed,best_val=best,seed=seed,config=self.cfg)
            save_pt(path,obj);return obj
        if not path.exists():checkpoint(start)
        for epoch in range(start+1,self.cfg['epochs']+1):
            if (self.root/'pause.request').exists():raise InterruptedError
            if hasattr(self,'before_epoch'):self.before_epoch(m,epoch)
            t=time.perf_counter();seed_all(seed*100003+epoch);m.train();total=0.;count=0;failure=None
            for b in self.loader('train',epoch,seed):
                inp,c,y=self.batch(b,'train');opt.zero_grad(set_to_none=True);pred=m(*inp,frame_candidates=c)
                loss=(pred-(y-self.mean)/self.mad).abs().mean()
                if not torch.isfinite(loss):failure='nonfinite_loss';break
                loss.backward()
                if self.cfg.get('gradient_clip_norm') is not None:
                    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),self.cfg['gradient_clip_norm'])
                    if not torch.isfinite(norm):
                        failure='nonfinite_gradient';break
                opt.step();total+=float(loss.detach())*len(y);count+=len(y)
            sched.step();loss_value=total/max(count,1)
            failure=failure or seed_loss_status([r['loss'] for r in history]+[loss_value])
            # Do not evaluate or differentiate a numerically failed model. Keep
            # its checkpoint and explicit failure status for the supervisor.
            if failure and self.cfg.get('fail_fast',False):
                elapsed+=time.perf_counter()-t
                row=dict(epoch=epoch,loss=loss_value,seconds=elapsed,stop_reason=failure)
                history.append(row);checkpoint(epoch)
                atomic_json(dest/'history.json',history)
                atomic_json(dest/'status.json',dict(status='failed',seed=seed,mode=mode,**row))
                print(f'{mode} | Seed {seed} | Epoch {epoch} | Failed {failure}',flush=True)
                return
            with torch.random.fork_rng(devices=[self.device.index] if self.device.type=='cuda' else []):
                torch.manual_seed(7317)
                val=self.evaluate(m,'valid');test=self.evaluate(m,'test')
                extra={}
                if epoch%self.cfg['diagnostic_every']==0 or epoch==self.cfg['epochs'] or failure:
                    torch.manual_seed(7317);extra['train_eval']=self.evaluate(m,'train')
                    extra['gradients']=self.gradients(m) if not failure else None
            elapsed+=time.perf_counter()-t
            pairwise_k = None
            if hasattr(m, 'pairwise_0') and hasattr(m.pairwise_0, 'k'):
                pairwise_k = float(m.pairwise_0.k.detach().cpu())
            push_modules = [module for module in m.modules()
                            if hasattr(module, 'push_scale') and hasattr(module, 'push_k_mode')]
            push_scales = [float(module.push_scale.detach().cpu()) for module in push_modules]
            push_global_k = [float(module.push_k.detach().cpu()) for module in push_modules
                             if module.push_k_mode == 'global']
            row=dict(epoch=epoch,loss=loss_value,val=val,test=test,seconds=elapsed,
                     stop_reason=failure,pairwise_k=pairwise_k,
                     push_scales=push_scales, push_global_k=push_global_k, **extra)
            assert np.isfinite([loss_value,val['full_mae'],test['full_mae'],val['pruned_mae'],test['pruned_mae']]).all() or failure
            history.append(row);improved=val['full_mae']<best
            if improved:best=val['full_mae']
            cp=checkpoint(epoch)
            if improved:save_pt(dest/'best.pt',cp)
            checkpoint_epochs=self.cfg.get('checkpoint_epochs',[])
            if epoch%self.cfg['diagnostic_every']==0 or epoch in checkpoint_epochs or (mode=='learned' and epoch in self.cfg['branch_epochs']):save_pt(dest/f'epoch_{epoch}.pt',cp)
            atomic_json(dest/'history.json',history)
            atomic_json(dest/'status.json',dict(status='failed' if failure else 'completed' if epoch==self.cfg['epochs'] else 'running',seed=seed,mode=mode,**row))
            if epoch%self.cfg.get('report_every',5)==0 or epoch==self.cfg['epochs'] or failure:
                k_text = '' if pairwise_k is None else f' | k {pairwise_k:.5f}'
                push_text = '' if not push_scales else f' | push |scale| {np.mean(np.abs(push_scales)):.5f}'
                if push_global_k:
                    push_text += f' | global k {np.mean(push_global_k):.5f}'
                print(f'{mode} | Seed {seed} | Epoch {epoch}/{self.cfg["epochs"]} | Loss {loss_value:.6f} | Val MAE {val["full_mae"]:.3f} | Test MAE {test["full_mae"]:.3f} | Val MSE {val["full_mse"]:.6f} | Test MSE {test["full_mse"]:.6f} | Pruned val {val["pruned_mae"]:.3f} | Pruned test {test["pruned_mae"]:.3f}{k_text}{push_text} | Time {elapsed/3600:.3f}',flush=True)
            if epoch==self.cfg.get('stop_after_epoch'):
                atomic_json(dest/'status.json',dict(status='prefix_ready',seed=seed,mode=mode,**row))
                return
            if failure:break
        if not history:return
        # Save per-molecule endpoint predictions for paired uncertainty analysis.
        with torch.random.fork_rng(devices=[self.device.index] if self.device.type=='cuda' else []):
            for split in ['train','valid','test']:
                torch.manual_seed(7317);metrics=self.evaluate(m,split,dest/f'final_{split}.npz')
                if split in ['valid','test']:
                    saved=history[-1]['val' if split=='valid' else 'test']
                    assert abs(metrics['full_mae']-saved['full_mae'])<.01
                    assert abs(metrics['pruned_mae']-saved['pruned_mae'])<.01
        atomic_json(dest/'endpoint_verified.json',dict(epoch=history[-1]['epoch'],prediction_checks=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--gpu',choices=['4060','5070','cpu'],default='4060');p.add_argument('--resume',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[11,12,13]);p.add_argument('--modes',nargs='+',default=['baseline','learned','random','fixed','argmax','prune_100','prune_300'])
    p.add_argument('--epochs',type=int,default=1000);p.add_argument('--pairwise-layers',type=int,default=1);p.add_argument('--batch-size',type=int,default=96);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--report-every',type=int,default=5)
    p.add_argument('--diagnostic-every',type=int,default=100);p.add_argument('--eval-train',type=int,default=2048)
    for split in ['train','valid','test']:p.add_argument('--num-'+split,type=int,default=-1)
    a=p.parse_args();root=a.root.resolve();cfg={k:v for k,v in vars(a).items() if k not in ['root','gpu','resume']}
    if a.resume:
        cfg=json.loads((root/'config.json').read_text())
    else:
        if root.exists():raise ValueError('Output directory already exists. Use resume or a fresh root.')
        if min(a.epochs,a.pairwise_layers,a.batch_size,a.diagnostic_every,a.eval_train)<1:raise ValueError('Counts must be positive')
        if not all(m in ['baseline','learned','random','fixed','argmax'] or (m.startswith('prune_') and m[6:].isdigit()) for m in cfg['modes']):raise ValueError('Unknown condition')
        branches=[int(m[6:]) for m in cfg['modes'] if m.startswith('prune_')]
        if branches and ('learned' not in cfg['modes'] or max(branches)>=a.epochs):raise ValueError('Branches require learned and a cutoff below the epoch budget')
        if branches and any(cfg['modes'].index('learned')>cfg['modes'].index('prune_'+str(e)) for e in branches):raise ValueError('Place learned before branch conditions')
        cfg['branch_epochs']=branches;root.mkdir(parents=True);atomic_json(root/'config.json',cfg)
    import psutil
    lock=root/'controller.json'
    if lock.exists():
        old=json.loads(lock.read_text())
        if old.get('running') and psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old.get('created',0))<1:raise ValueError('Study already running')
    atomic_json(lock,dict(pid=os.getpid(),created=psutil.Process().create_time(),running=True,gpu=a.gpu))
    (root/'pause.request').unlink(missing_ok=True)
    signal.signal(signal.SIGINT,lambda *_:(root/'pause.request').touch())
    status='completed'
    try:
        study=Study(root,cfg,a.gpu)
        for seed in cfg['seeds']:
            for mode in cfg['modes']:study.run(mode,seed)
    except (InterruptedError,FramePrecomputePaused):
        status='paused'
        if 'study' in locals() and hasattr(study,'active_dir'):
            path=study.active_dir/'status.json'
            saved=json.loads(path.read_text()) if path.exists() else {}
            saved['status']='paused';atomic_json(path,saved)
        print('Paused at saved boundary.',flush=True)
    except Exception:
        status='error';raise
    finally:
        atomic_json(lock,dict(pid=os.getpid(),running=False,status=status,gpu=a.gpu))
    return 75 if status=='paused' else 0
if __name__=='__main__':raise SystemExit(main())
