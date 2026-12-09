"""Matched EGNN(8), gradient-isolated hybrid and early-bypass experiments."""
import json
from pathlib import Path
import torch
from pairwise_mechanism_study import Study, save_pt
from qm9.models_pairwise import HybridEGNN
from qm9.training_runtime import atomic_json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'qm9/experiments/hybrid71_triplet/seed_5/learned_attempt_1/seed_5/learned/epoch_300.pt'


class IsolationStudy(Study):
    def model(self,seed,mode):
        reference=super().model(seed,'learned')
        if mode=='egnn8':
            model=HybridEGNN(in_node_nf=15,in_edge_nf=0,hidden_nf=128,pairwise_nf=64,
                device=self.device,n_standard_layers=8,n_pairwise_layers=0,
                pairwise_layer_type='sym_asym_bottleneck',attention=1,node_attr=0,
                frame_selection='learned_gumbel_single',fast_path=True)
            # Preserve identical initial first seven layers AND readout.
            shared={k:v for k,v in reference.state_dict().items() if k in model.state_dict()}
            model.load_state_dict(shared,strict=False)
            return model
        reference.gradient_isolated=mode=='isolated'
        return reference

    def before_epoch(self,model,epoch):
        if self.cfg['mode']=='bypass300':
            cut=1 if self.cfg['epochs']==2 else 300
            model.n_pairwise_layers=int(epoch<=cut)
            if epoch==cut+1:
                print(f'Bypassing pairwise permanently after epoch {cut}; retaining optimizer and scheduler.',flush=True)

    def run(self,mode,seed):
        dest=self.root/f'seed_{seed}'/mode
        if mode=='bypass300' and seed==5 and self.cfg['epochs']==1000 and not (dest/'checkpoint.pt').exists():
            if not SOURCE.exists():
                raise FileNotFoundError(f'Expected saved epoch-300 checkpoint: {SOURCE}')
            cp=torch.load(SOURCE,map_location='cpu',weights_only=False)
            assert cp['epoch']==300 and cp['seed']==seed
            for key in ['epochs','pairwise_layers','batch_size','lr','num_train','num_valid','num_test']:
                assert cp['config'][key]==self.cfg[key], f'Incompatible source setting: {key}'
            # Validate tensors strictly before importing optimizer state.
            probe=self.model(seed,mode);probe.load_state_dict(cp['model'],strict=True)
            source_meta=json.loads((SOURCE.parents[2]/'data_metadata.json').read_text())
            assert source_meta['cache']['fingerprint']==self.cache.metadata['fingerprint']
            assert source_meta['target_mean']==float(self.mean) and source_meta['target_mad']==float(self.mad)
            before={s:self.evaluate(probe,s) for s in ['train','valid','test']}
            dest.mkdir(parents=True,exist_ok=True)
            atomic_json(dest/'switch_evaluation.json',dict(epoch=300,metrics=before))
            atomic_json(dest/'branch_source.json',dict(path=str(SOURCE),epoch=300,
                inherited_seconds=cp['seconds'],source_config=cp['config'],optimizer_preserved=True,
                scheduler_preserved=True,data_fingerprint_verified=True))
            cp['config']=self.cfg
            cp['best_val']=float('inf')  # Select best only within this branch.
            save_pt(dest/'checkpoint.pt',cp)
            print('Restoring completed learned hybrid at epoch 300; only 700 training epochs remain.',flush=True)
        # Fallback seeds train their own 300-epoch prefix, never reuse seed 5.
        return super().run(mode,seed)
