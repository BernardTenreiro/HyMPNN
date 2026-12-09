"""Three interventions from the SAME saved ordinary Hybrid(7,1) prefix."""
import hashlib
import json
from pathlib import Path
import torch
from pairwise_mechanism_study import Study, save_pt
from qm9.training_runtime import atomic_json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'qm9/experiments/hybrid71_triplet/seed_5/learned_attempt_1/seed_5/learned/epoch_200.pt'


def prepare_smoke_prefix(root,cfg):
    prefix=root/'smoke_prefix'
    if (prefix/'seed_5/learned/epoch_1.pt').exists():return
    prefix.mkdir(exist_ok=True)
    study=Study(prefix,dict(cfg,frame_cache=str(root/'frames.pt')),'cpu')
    def stop(model,epoch):
        if epoch>1:raise InterruptedError
    study.before_epoch=stop
    try:study.run('learned',5)
    except InterruptedError:pass
    if not (prefix/'seed_5/learned/epoch_1.pt').exists():
        raise RuntimeError('Smoke prefix failed; inspect its history.')


class Branch200Study(Study):
    def model(self,seed,mode):
        m=super().model(seed,'learned')
        m.gradient_isolated=mode=='isolated200'
        return m

    def before_epoch(self,m,epoch):
        m.n_pairwise_layers=0 if self.cfg['mode'].startswith('bypass') else 1

    def run(self,mode,seed):
        dest=self.root/f'seed_{seed}'/mode
        path=dest/'checkpoint.pt'
        requested_cut=int(mode.removeprefix('bypass')) if self.cfg.get('suite')=='bypass_sweep' else 200
        cut=1 if self.cfg['epochs']==2 else requested_cut
        source=(self.root.parents[1]/'smoke_prefix/seed_5/learned/epoch_1.pt'
                if cut==1 else SOURCE.with_name(f'epoch_{cut}.pt'))
        if not path.exists():
            cp=torch.load(source,map_location='cpu',weights_only=False)
            assert cp['seed']==seed and cp['epoch']==cut
            for key in ['epochs','pairwise_layers','batch_size','lr','num_train','num_valid','num_test']:
                assert cp['config'][key]==self.cfg[key],f'Incompatible source {key}'
            metadata=json.loads((source.parents[2]/'data_metadata.json').read_text())
            assert metadata['cache']['fingerprint']==self.cache.metadata['fingerprint']
            assert metadata['target_mean']==float(self.mean) and metadata['target_mad']==float(self.mad)
            m=self.model(seed,mode);m.load_state_dict(cp['model'],strict=True)
            # Eval forward is unchanged by gradient isolation. Capture both
            # full and pruned BEFORE any epoch-201 update, for every branch.
            metrics={s:self.evaluate(m,s) for s in ['train','valid','test']}
            dest.mkdir(parents=True,exist_ok=True)
            atomic_json(dest/'switch_evaluation.json',dict(epoch=cut,metrics=metrics))
            atomic_json(dest/'branch_source.json',dict(path=str(source),epoch=cut,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                inherited_seconds=cp['seconds'],source_config=cp['config'],
                optimizer_preserved=True,scheduler_preserved=True,data_verified=True))
            cp['config']=self.cfg;cp['best_val']=float('inf')
            save_pt(path,cp)
            print(f'{mode}: imported shared epoch {cut}; continuing to {self.cfg["epochs"]}.',flush=True)
        return super().run(mode,seed)
