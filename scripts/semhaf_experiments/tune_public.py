
from pathlib import Path
import argparse
import copy
import json

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.nn import functional as F

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT as root

parser=argparse.ArgumentParser()
parser.add_argument('dataset',choices=['bcic2a','bcic2b'])
parser.add_argument('--model', choices=['semhaf', 'fbcnet'], default='semhaf')
args=parser.parse_args()
torch.set_num_threads(2)
torch.manual_seed(42)
device=torch.device('cuda')
(root / dataset).mkdir(parents=True, exist_ok=True)
dataset=args.dataset
prefix,classes=('A',4) if dataset=='bcic2a' else ('B',2)
suffix = '' if args.model == 'semhaf' else '_fbcnet'

def load(tag, session):
    with np.load(Path('data/processed')/dataset/f'{tag}{session}.npz') as payload:
        keep=~payload['artifact']
        source=payload['raw_x'][keep]
        y=payload['y'][keep]
    return make_filter_bank(source),y

@torch.inference_mode()
def predict(model,x):
    model.eval()
    return torch.cat([model(batch).softmax(-1) for batch in x.split(64)]).cpu().numpy()

def checkpoint(tag,directory):
    return torch.load(Path('outputs/checkpoints')/dataset/directory/f'{tag}.pt',map_location='cpu',weights_only=True)

def model_of(payload,n):
    model=build_model(payload['model_name'],n_channels=n,n_times=1000,n_classes=classes)
    model.load_state_dict(payload['model'])
    return model.to(device)

def normalize(x,payload):
    return torch.from_numpy(apply_norm_stats(x,payload['norm_stats'])).to(device)

results=[]
for subject in range(1,10):
    tag=f'{prefix}{subject:02d}'
    final=checkpoint(tag,'se_mhaf_conformer_final' if args.model=='semhaf' else 'fbcnet')
    baseline=checkpoint(tag,'fbcnet')
    v2=checkpoint(tag,'se_mhaf_conformer_v2')
    x,y=load(tag,'T')
    val_seed=final['config']['seed']+subject
    fit,val=train_test_split(np.arange(len(y)), test_size=0.2, random_state=val_seed,stratify=y)
    final_t=normalize(x,final)
    fbc_t=normalize(x[val],baseline)
    v2_t=normalize(x[val],v2)
    n=x.shape[2]
    final_model=model_of(final,n)
    fbc_model=model_of(baseline,n)
    v2_model=model_of(v2,n)
    val_final=predict(final_model,final_t[val])
    val_fbc=predict(fbc_model,fbc_t)
    val_v2=predict(v2_model,v2_t)
    targets=torch.as_tensor(y,device=device,dtype=torch.long)

    def rank(probs):
        return (float((probs.argmax(-1)==y[val]).mean()),
                float(np.log(np.clip(probs[np.arange(len(val)),y[val]],1e-8,1)).mean()))

    best_rank=rank(val_final)
    best_state=copy.deepcopy(final_model.state_dict())
    best_run=('archived',0)
    fit_t=final_t[fit]
    for mode,lr in [('heads',0.00035),('all',0.00008)]:
        model=model_of(final,n)
        for name,param in model.named_parameters():
            param.requires_grad_(mode=='all' or name.startswith(('classifier','fbc_branch.classifier','residual_classifier','residual_scale','temporal_classifier','expert_mix_logits')))
        opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=lr,weight_decay=0.01)
        for epoch in range(1,13):
            model.train()
            if mode=='heads':
                (model.fbc_branch if args.model=='semhaf' else model).spatial.eval()
            for batch in torch.randperm(len(fit),device=device).split(32):
                if len(batch)<2:
                    continue
                input_batch=fit_t[batch]
                # Shift all bands together by a few samples while keeping the trial label.
                shift=int(torch.randint(-15,16,(1,),device=device))
                if shift:
                    input_batch=torch.roll(input_batch,shift,dims=-1)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(input_batch),targets[fit][batch],label_smoothing=0.03)
                loss.backward()
                opt.step()
            candidate=predict(model,final_t[val])
            score=rank(candidate)
            if score>best_rank:
                best_rank=score
                best_state=copy.deepcopy(model.state_dict())
                best_run=(mode,epoch)
    tuned=model_of(final,n)
    tuned.load_state_dict(best_state)
    val_tuned=predict(tuned,final_t[val])
    alternatives={
        'tuned': (1,0,0,0),
        'archived_final': (0,1,0,0),
        'tuned_fbc': (.6,0,.4,0),
        'tuned_v2': (.6,0,0,.4),
        'three_way': (.5,0,.25,.25),
    }

    def blend(predictions,weights):
        return sum(weight*part for part,weight in zip(predictions,weights))

    selected=max(alternatives,key=lambda key:rank(blend([val_tuned,val_final,val_fbc,val_v2],alternatives[key])))
    e,truth=load(tag,'E')
    final_e=normalize(e,final)
    probs=[predict(tuned,final_e),predict(final_model,final_e),predict(fbc_model,normalize(e,baseline)),predict(v2_model,normalize(e,v2))]
    model_results={key: float((blend(probs,weights).argmax(-1)==truth).mean()) for key,weights in alternatives.items()}
    base_predictions=probs[2].argmax(-1)
    selected_predictions=blend(probs,alternatives[selected]).argmax(-1)
    row=dict(subject=tag,n=len(truth),archived_fbc=float(np.mean(base_predictions==truth)),
        archived_final=float(np.mean(probs[1].argmax(-1)==truth)), tuned=model_results['tuned'],
        tuning=list(best_run),blend=selected,blend_accuracy=model_results[selected],variants=model_results,
        truth=truth.tolist(),baseline_predictions=base_predictions.tolist(),
        tuned_predictions=probs[0].argmax(-1).tolist(),blend_predictions=selected_predictions.tolist())
    results.append(row)
    tuned_checkpoint=copy.deepcopy(final)
    tuned_checkpoint['model']={key:value.detach().cpu() for key,value in tuned.state_dict().items()}
    tuned_checkpoint['finetuning']={'variant':best_run,'validation_accuracy':best_rank[0],'seed':42,'selection':'same 80/20 T split, E evaluated after selection'}
    tuned_checkpoint.pop('test_metrics',None)
    torch.save(tuned_checkpoint,root/dataset/f'{tag}_tuned{suffix}.pt')
    print({k:v for k,v in row.items() if k not in ('truth','baseline_predictions','tuned_predictions','blend_predictions','variants')},flush=True)
    (root/f'{dataset}{suffix}.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print({key:np.mean([v[key] for v in results]) for key in ['archived_fbc','archived_final','tuned','blend_accuracy']},flush=True)
