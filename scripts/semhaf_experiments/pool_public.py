
"""Pool aligned public training sessions, then fine-tune per participant."""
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

p=argparse.ArgumentParser()
p.add_argument('dataset',choices=['bcic2a','bcic2b'])
p.add_argument('--model', choices=['semhaf', 'fbcnet'], default='semhaf')
p.add_argument('--whole-run', action='store_true', help='Validate on the final BCIC 2a training run')
preprocessing = p.add_mutually_exclusive_group()
preprocessing.add_argument('--band-alignment', action='store_true')
preprocessing.add_argument('--surface-laplacian', action='store_true')
args=p.parse_args()
dataset=args.dataset
if args.whole_run and dataset != 'bcic2a':
    p.error('--whole-run uses the six training runs in BCIC 2a')
if args.surface_laplacian:
    if dataset != 'bcic2a':
        p.error('Surface Laplacian requires the 22 monopolar BCIC 2a electrodes')
    from bci_maze.lk_mini.semhaf import BCIC2A_CHANNEL_NAMES
    from surface_reference import surface_reference
    laplacian = surface_reference(BCIC2A_CHANNEL_NAMES)
model_name = 'se_mhaf_conformer_final_logvar' if args.model == 'semhaf' else 'fbcnet'
suffix = '' if args.model == 'semhaf' else '_fbcnet'
preprocessing_suffix = '_surface' if args.surface_laplacian else ('_bands' if args.band_alignment else '')
split_suffix = '_whole_run' if args.whole_run else ''
run_suffix = preprocessing_suffix + split_suffix + suffix
prefix,classes=('A',4) if dataset=='bcic2a' else ('B',2)
(root / dataset).mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(2)
device=torch.device('cuda')
torch.backends.cudnn.allow_tf32=True
torch.backends.cuda.matmul.allow_tf32=True

def read(tag,session):
    with np.load(Path('data/processed',dataset,f'{tag}{session}.npz')) as z:
        mask=~z['artifact']
        return z['raw_x'][mask],z['y'][mask]

def whole_run_split(tag):
    import mne

    raw = mne.io.read_raw_gdf(Path('data/BCIC2a', f'{tag}T.gdf'), preload=False, verbose='ERROR')
    onsets = raw.annotations.onset[raw.annotations.description == '768']
    boundaries = raw.annotations.onset[raw.annotations.description == '32766']
    run = np.searchsorted(boundaries, onsets, side='right')
    with np.load(Path('data/processed/bcic2a', f'{tag}T.npz')) as data:
        keep = ~data['artifact']
        run = run[keep]
        labels = data['y'][keep]
    fit = np.flatnonzero(run != run[-1])
    val = np.flatnonzero(run == run[-1])
    if len(np.unique(run)) != 6 or any(len(np.unique(labels[part])) != classes for part in (fit, val)):
        raise ValueError(f'{tag} has an incomplete set of runs or classes')
    return fit, val


def fit_whitener(data):
    covariance=np.einsum('n...ct,n...dt->...cd',data,data,optimize=True,dtype=np.float64)/(len(data)*data.shape[-1])
    evals,v=np.linalg.eigh(covariance)
    floor = evals.mean(axis=-1, keepdims=True) * .02
    return ((v * np.maximum(evals,floor)[...,None,:]**(-.5)) @ v.swapaxes(-1,-2)).astype(np.float32)

def align(raw,whitener):
    if whitener.ndim == 3:
        return whitener[None] @ make_filter_bank(raw, zero_phase=True)
    return make_filter_bank(whitener[None]@raw)

def scores(y,p):
    return (float((p.argmax(-1)==y).mean()),float(np.log(p[np.arange(len(y)),y].clip(1e-8)).mean()))

@torch.inference_mode()
def predict(model,values):
    model.eval()
    return torch.cat([model(batch.to(device)).softmax(-1).cpu() for batch in values.split(64)]).numpy()

def model_new(n):
    return build_model(model_name,n_channels=n,n_times=1000,n_classes=classes).to(device)

def epoch(model,opt,data,y,batch_size):
    model.train()
    if args.band_alignment:
        classes = [torch.where(y == label)[0] for label in torch.unique(y)]
        sources = torch.empty((len(y),4), dtype=torch.long)
        for members in classes:
            sources[members] = members[torch.randint(len(members),(len(members),4))]
    for index in torch.randperm(len(y)).split(batch_size):
        if len(index)<2: continue
        x=data[index].to(device)
        if args.band_alignment:
            # Recombine same-class trials at the log-variance window boundaries.
            augmented = torch.cat([data[sources[index,window],...,window*250:(window+1)*250]
                                   for window in range(4)],dim=-1).to(device)
            x = torch.cat((x,augmented),dim=0)
        target=y[index].to(device)
        if args.band_alignment:
            target = target.repeat(2)
        opt.zero_grad(set_to_none=True)
        # Temporal jitter and moderate band gain perturbation are restricted to training trials.
        if not args.band_alignment:
            x=torch.roll(x,int(torch.randint(-24,25,(1,))),dims=-1)
        gain=(1+.12*torch.randn((len(x),x.shape[1],1,1),device=device)).clamp(.6,1.4)
        with torch.autocast('cuda',dtype=torch.float16):
            prediction=model(x*gain)
        loss=F.cross_entropy(prediction.float(),target,label_smoothing=.06)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()

def fit_individual(raw, labels, fit, val, tag):
    values = make_filter_bank(raw)
    norm = dict(mean=values[fit].mean(axis=(0, 3), keepdims=True),
                std=values[fit].std(axis=(0, 3), keepdims=True).clip(1e-4))
    values = torch.from_numpy(apply_norm_stats(values, norm))
    training = values[fit]
    target = torch.from_numpy(labels[fit]).long()
    model = model_new(raw.shape[-2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.008)
    best = (-1., -np.inf)
    for epoch_number in range(1, 49):
        epoch(model, optimizer, training, target, 32)
        score = scores(labels[val], predict(model, values[val]))
        if score > best:
            best = score
            best_epoch = epoch_number
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    checkpoint = dict(model=best_state, model_name=model_name,
                      norm_stats={key: value.tolist() for key, value in norm.items()},
                      epoch=best_epoch, validation_accuracy=best[0])
    torch.save(checkpoint, root / dataset / f'{tag}_tuned{split_suffix}{suffix}.pt')
    return model, checkpoint, predict(model, values[val])


subjects=[]
for i in range(1,10):
    tag=f'{prefix}{i:02d}'
    raw,y=read(tag,'T')
    train,val = (whole_run_split(tag) if args.whole_run else
                 train_test_split(np.arange(len(y)),test_size=.2,random_state=42+i,stratify=y))
    if args.surface_laplacian:
        whitener = laplacian
    else:
        whiten_input=make_filter_bank(raw[train],zero_phase=True) if args.band_alignment else raw[train]
        whitener=fit_whitener(whiten_input)
    x=align(raw,whitener)
    # Pooled inputs share alignment. Normalize with within-participant T-training statistics.
    sd=x[train].std(axis=(0,3),keepdims=True).clip(1e-4)
    xm=x[train].mean(axis=(0,3),keepdims=True)
    x-=xm
    x/=sd
    subjects.append((tag,x,y,train,val,whitener,xm,sd))

pooled_x=torch.from_numpy(np.concatenate([x[train] for _,x,_,train,*_ in subjects],axis=0))
pooled_y=torch.from_numpy(np.concatenate([y[train] for _,_,y,train,*_ in subjects],axis=0)).long()
model=model_new(pooled_x.shape[-2])
optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.008)
best_score=(-1.,-np.inf)
for i in range(1,17):
    epoch(model,optimizer,pooled_x,pooled_y,48)
    val_scores=[scores(y[val],predict(model,torch.from_numpy(x[val]))) for _,x,y,_,val,*_ in subjects]
    score=tuple(np.mean(val_scores,axis=0))
    if score>best_score:
        best_score=score
        pooled=copy.deepcopy(model.state_dict())
        best_epoch=i
    print(dataset,'pool',i,round(score[0]*100,2),flush=True)
pool_path=root/dataset/f'pooled_aligned{run_suffix}.pt'
torch.save(dict(model={k:v.detach().cpu() for k,v in pooled.items()}, epoch=best_epoch,
                T_validation_accuracy=float(best_score[0])), pool_path)
del pooled_x,pooled_y
rows=[]
for tag,x,y,train,val,whitener,mean,std in subjects:
    target=model_new(x.shape[-2])
    target.load_state_dict(pooled)
    train_x=torch.from_numpy(x[train])
    train_y=torch.from_numpy(y[train]).long()
    val_x=torch.from_numpy(x[val])
    best_state=copy.deepcopy(target.state_dict())
    prob_val=predict(target,val_x)
    best=scores(y[val],prob_val)
    opt=torch.optim.AdamW(target.parameters(),lr=.00022,weight_decay=.01)
    best_epoch=0
    for i in range(1,17):
        epoch(target,opt,train_x,train_y,32)
        result=predict(target,val_x)
        score=scores(y[val],result)
        if score>best:
            best=score
            prob_val=result
            best_state=copy.deepcopy(target.state_dict())
            best_epoch=i
    target.load_state_dict(best_state)
    raw_t,_=read(tag,'T')
    if args.whole_run:
        archived, fine, prev_val = fit_individual(raw_t, y, train, val, tag)
    else:
        fine=torch.load(root/dataset/f'{tag}_tuned{suffix}.pt',map_location='cpu',weights_only=True)
        archived=build_model(fine['model_name'],n_channels=x.shape[-2],n_times=1000,n_classes=classes).to(device)
        archived.load_state_dict(fine['model'])
        prev_val=predict(archived,torch.from_numpy(apply_norm_stats(make_filter_bank(raw_t[val]),fine['norm_stats'])))
    options=(0.,.25,.5,.75,1.)
    weight=max(options,key=lambda w:scores(y[val], w*prob_val+(1-w)*prev_val))
    raw_e,labels=read(tag,'E')
    aligned=align(raw_e,whitener)
    p_t=predict(target,torch.from_numpy((aligned-mean)/std))
    p_o=predict(archived,torch.from_numpy(apply_norm_stats(make_filter_bank(raw_e),fine['norm_stats'])))
    p_f=weight*p_t+(1-weight)*p_o
    row=dict(subject=tag,weight=weight,best_epoch=best_epoch,
             pooled_transfer=scores(labels,p_t)[0],tuned=scores(labels,p_o)[0],combined=scores(labels,p_f)[0],
             labels=labels.tolist(),predictions=p_f.argmax(-1).tolist())
    if args.whole_run:
        validation = weight * prob_val + (1 - weight) * prev_val
        row.update(fit_n=len(train), validation_n=len(val), validation_accuracy=scores(y[val], validation)[0])
    rows.append(row)
    torch.save(dict(model={k:v.detach().cpu() for k,v in target.state_dict().items()},
        whitener=torch.from_numpy(whitener),mean=torch.from_numpy(mean),std=torch.from_numpy(std),weight=weight,
        T_validation_accuracy=best[0],epoch=best_epoch,model_name=model_name),
        root/dataset/f'{tag}_pooled_transfer{run_suffix}.pt')
    print(dataset,tag,weight,best_epoch,round(row['pooled_transfer']*100,2),round(row['combined']*100,2),flush=True)
    (root/f'{dataset}_pooled_transfer{run_suffix}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
print({key:np.mean([v[key] for v in rows]) for key in ['pooled_transfer','tuned','combined']})
