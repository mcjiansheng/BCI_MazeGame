"""Train attention over both the pre-cue and motor-imagery windows."""

import argparse
import copy
import json

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from bci_maze.lk_mini.semhaf import load_semhaf_bundle
from bci_maze.models import build_model
from bci_maze.models.se_mhaf_conformer_final import BandSqueezeExcitation
from bci_maze.models.se_mhaf_conformer_v2 import StableMHAFBlock
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT
from evaluate_pooled import paired_statistics
from pairwise_personal import load_public
from personal_rest import channel_interpolator, collect
from public_rest import load_session, logvar


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAINING_EPOCHS = (0, 2, 4, 8, 14, 22, 32)


class JointWindowHead(nn.Module):
    def __init__(self, classes: int, attention: bool):
        super().__init__()
        self.fbc_head = nn.Linear(6 * 9 * 32, classes)
        self.attention = attention
        if self.attention:
            width = 32
            self.band_se = BandSqueezeExcitation(9, 32)
            self.projection = nn.Sequential(nn.Linear(32, width), nn.LayerNorm(width))
            self.band_positions = nn.Parameter(torch.randn(1, 9, 1, width) * .02)
            self.window_positions = nn.Parameter(torch.randn(1, 1, 6, width) * .02)
            self.encoder = nn.ModuleList(StableMHAFBlock(width, 4, .25, expansion=2) for _ in range(2))
            self.comparison = nn.Sequential(nn.LayerNorm(width), nn.Flatten(), nn.Dropout(.35),
                                            nn.Linear(9 * 4 * width, classes))

    def forward(self, windows):
        baseline = windows[:, :, :2]
        task = windows[:, :, 2:]
        relative = task - baseline.mean(2, keepdim=True)
        linear = self.fbc_head(torch.cat((baseline, relative), 2).flatten(1))
        if not self.attention:
            return linear
        tokens = self.projection(self.band_se(windows)) + self.band_positions + self.window_positions
        tokens = tokens.flatten(1, 2)
        previous = None
        for block in self.encoder:
            tokens, previous = block(tokens, previous)
        tokens = tokens.reshape(len(windows), 9, 6, -1)
        contrast = tokens[:, :, 2:] - tokens[:, :, :2].mean(2, keepdim=True)
        return linear + .4 * self.comparison(contrast)


@torch.inference_mode()
def windows_for(task, rest, backbone, norm):
    backbone.eval()
    task = torch.from_numpy(apply_norm_stats(task, norm))
    rest = torch.from_numpy(apply_norm_stats(rest, norm))
    result, priors = [], []
    for motor, quiet in zip(task.split(32), rest.split(32), strict=True):
        motor = motor.to(DEVICE)
        quiet = quiet.to(DEVICE)
        motor_power = logvar(backbone.spatial, motor)
        rest_power = logvar(backbone.spatial, quiet)
        result.append(torch.cat((rest_power, motor_power), dim=2).cpu().numpy())
        priors.append(backbone.classifier(motor_power.permute(0, 1, 3, 2).flatten(1)).softmax(-1).cpu().numpy())
    return np.concatenate(result), np.concatenate(priors)


def normalize(windows, fit):
    center = windows[fit].mean(axis=(0, 2), keepdims=True)
    spread = windows[fit].std(axis=(0, 2), keepdims=True).clip(.2)
    return transform(windows, center, spread), center, spread


def transform(windows, center, spread):
    return torch.from_numpy(((windows - center) / spread).clip(-6, 6)).to(DEVICE)


def rank(labels, probabilities, balanced):
    prediction = probabilities.argmax(-1)
    if balanced:
        rate = np.mean([np.mean(prediction[labels == k] == k) for k in np.unique(labels)])
    else:
        rate = np.mean(prediction == labels)
    logp = np.log(probabilities[np.arange(len(labels)), labels].clip(1e-8)).mean()
    return float(rate), float(logp)


@torch.inference_mode()
def predict(model, values):
    model.eval()
    return torch.cat([model(batch).softmax(-1).cpu() for batch in values.split(64)]).numpy()


def train_epoch(model, optimizer, values, labels, seed):
    model.train()
    generator = torch.Generator().manual_seed(seed)
    class_weight = (len(labels) / (int(labels.max()) + 1) / torch.bincount(labels)).float()
    for indices in torch.randperm(len(labels), generator=generator).split(32):
        x = values[indices]
        offset = .10 * torch.randn((*x.shape[:-2], 1, x.shape[-1]), device=DEVICE)
        x = x + offset + .05 * torch.randn_like(x)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), labels[indices], weight=class_weight, label_smoothing=.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()


def fit_head(kind, values, labels, validation, prior, seed, *, balanced, head_type=JointWindowHead):
    val_x, val_y = validation
    torch.manual_seed(seed)
    model = head_type(len(np.unique(labels)), attention=kind == 'semhaf').to(DEVICE)
    targets = torch.from_numpy(labels).long().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.06)
    options = (0., .15, .3, .5, .75, 1.) if prior is not None else (1.,)
    best = (-np.inf, -np.inf)
    for epoch in range(TRAINING_EPOCHS[-1] + 1):
        if epoch:
            train_epoch(model, optimizer, values, targets, seed + epoch)
        if epoch in TRAINING_EPOCHS:
            candidate = predict(model, val_x)
            for weight in options:
                p = weight * candidate + (1 - weight) * prior if prior is not None else candidate
                score = rank(val_y, p, balanced)
                if score > best:
                    chosen, best = (epoch, weight), score
                    state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, chosen, best[0]


def save_head(path, model, center, spread, **metadata):
    torch.save(dict(model={name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                    center=torch.from_numpy(center), spread=torch.from_numpy(spread), **metadata), path)


def public(index):
    tag = f'A{index:02d}'
    folder = ROOT / 'bcic2a'
    checkpoint = torch.load(folder / f'{tag}_tuned_fbcnet.pt', weights_only=True, map_location='cpu')
    backbone = build_model('fbcnet').to(DEVICE)
    backbone.load_state_dict(checkpoint['model'])
    task, rest, labels, _ = load_session(tag, 'T')
    fit, val = train_test_split(np.arange(len(labels)), test_size=.2, random_state=42 + index, stratify=labels)
    windows, p = windows_for(task, rest, backbone, checkpoint['norm_stats'])
    values, center, spread = normalize(windows, fit)
    fitted = {kind: fit_head(kind, values[fit], labels[fit], (values[val], labels[val]), p[val], 42 + index,
                             balanced=False) for kind in ('fbcnet', 'semhaf')}
    test, quiet, truth, _ = load_session(tag, 'E')
    windows, prior = windows_for(test, quiet, backbone, checkpoint['norm_stats'])
    x = transform(windows, center, spread)
    results = dict(subject=tag, labels=truth.tolist(), prior_accuracy=rank(truth, prior, False)[0])
    for kind, (model, (epoch, weight), val_accuracy) in fitted.items():
        p = weight * predict(model, x) + (1 - weight) * prior
        results[kind] = dict(accuracy=rank(truth, p, False)[0], epoch=epoch, weight=weight,
                             validation_accuracy=val_accuracy, predictions=p.argmax(-1).tolist())
        save_head(folder / f'{tag}_joint_windows_{kind}.pt', model, center, spread, epoch=epoch, weight=weight)
    return results


def lk_windows(task, rest, bundle):
    filtered_task = make_filter_bank(task - task.mean(axis=1, keepdims=True))
    filtered_rest = make_filter_bank(rest - rest.mean(axis=1, keepdims=True))
    stats = {'mean': bundle.mean, 'std': bundle.std}
    return windows_for(filtered_task, filtered_rest, bundle.model.fbc_branch.to(DEVICE), stats)


def personal_pretraining(bundle):
    parts, targets = [], []
    for index in range(1, 10):
        task, rest, labels = load_public(f'A{index:02d}')
        window, _ = lk_windows(task, rest, bundle)
        x, _, _ = normalize(window, slice(None))
        parts.append(x)
        targets.append(labels)
    x = torch.cat(parts[:-1])
    labels = np.concatenate(targets[:-1])
    controls = {}
    for kind in ('fbcnet', 'semhaf'):
        model, (epoch, _), score = fit_head(kind, x, labels, (parts[-1], targets[-1]), None, 42, balanced=True)
        controls[kind] = model
        print('public pretraining', kind, epoch, round(score * 100, 2), flush=True)
    return controls


def personal(tag, bundle, pretrained, repair):
    trials = collect(tag, repair=repair)
    if not trials:
        return None
    fit = np.array([trial.day < trials[-1].day for trial in trials])
    test = ~fit
    labels = np.array([trial.label for trial in trials])
    if any(np.unique(labels[mask]).size < 2 for mask in (fit, test)):
        return None
    windows, prior = lk_windows(np.stack([trial.task for trial in trials]),
                                np.stack([trial.rest for trial in trials]), bundle)
    data, center, spread = normalize(windows, fit)
    target = torch.from_numpy(labels[fit]).long().to(DEVICE)
    result = dict(subject=tag, labels=labels[test].tolist(), fit_n=int(fit.sum()),
                  prior_accuracy=rank(labels[test], prior[test], True)[0])
    for kind, starting in pretrained.items():
        torch.manual_seed(42)
        model = copy.deepcopy(starting)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.06)
        for epoch in range(1, 9):
            train_epoch(model, optimizer, data[fit], target, 42 + epoch)
        guess = predict(model, data[test])
        result[kind] = dict(accuracy=rank(labels[test], guess, True)[0], predictions=guess.argmax(-1).tolist())
        save_head(ROOT / 'personal' / f'{tag}_joint_windows_{kind}.pt', model, center, spread, epoch=8, weight=1.)
    return result


def main(dataset):
    torch.set_num_threads(2)
    rows = []
    with threadpool_limits(limits=2):
        if dataset == 'personal':
            bundle = load_semhaf_bundle('outputs/pretrained/lk_semhaf16.pt', device='cpu')
            pretrained = personal_pretraining(bundle)
            repair = channel_interpolator()
            subjects = ('S01', 'S02', 'S03', 'S04')
        else:
            subjects = range(1, 10)
        for subject in subjects:
            row = personal(subject, bundle, pretrained, repair) if dataset == 'personal' else public(subject)
            if row is not None:
                rows.append(row)
                print(row['subject'], {kind: round(row[kind]['accuracy'] * 100, 2)
                                       for kind in ('fbcnet', 'semhaf')}, flush=True)
            else:
                print(subject, 'no qualifying cross-day split', flush=True)
    stats = paired_statistics([r['semhaf']['accuracy'] for r in rows], [r['fbcnet']['accuracy'] for r in rows])
    (ROOT / f'{dataset}_joint_windows.json').write_text(json.dumps(dict(subjects=rows, stats=stats), indent=2),
                                                       encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'personal'))
    main(parser.parse_args().dataset)
