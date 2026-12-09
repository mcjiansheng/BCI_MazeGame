"""Evaluate supervised spatial filters and hemisphere reflection with matched controls."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from bci_maze.lk_mini.semhaf import BCIC2A_CHANNEL_NAMES
from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES
from bci_maze.models.se_mhaf_conformer_final import BandSqueezeExcitation
from bci_maze.models.se_mhaf_conformer_v2 import StableMHAFBlock
from bci_maze.training import apply_norm_stats
from bci_maze.preprocessing import make_filter_bank
from bci_maze.models import build_model

from experiment_paths import ROOT
from evaluate_pooled import paired_statistics
from personal_rest import collect


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BANDS = ((6, 10), (8, 12), (10, 14), (13, 18), (17, 23), (21, 28), (25, 35))


def reflection(names):
    pairs = {'1': '2', '2': '1', '3': '4', '4': '3', '5': '6', '6': '5'}
    return np.array([names.index(name[:-1] + pairs.get(name[-1], name[-1])) for name in names])


def covariance(task, rest=None):
    matrices = []
    references = []
    for band in BANDS:
        sos = butter(4, band, fs=250, btype='bandpass', output='sos')
        filtered = sosfiltfilt(sos, task, axis=-1)
        segments = np.stack((filtered[..., :500], filtered[..., 250:750], filtered[..., 500:]), axis=1)
        matrices.append((segments @ segments.swapaxes(-1, -2)) / 500)
        if rest is not None:
            baseline = sosfiltfilt(sos, rest, axis=-1)
            references.append((baseline @ baseline.swapaxes(-1, -2)) / rest.shape[-1])
    return np.stack(matrices, axis=1), np.stack(references, axis=1) if references else None


def fit_spatial_filters(cov, labels, classes):
    channels = cov.shape[-1]
    identity = np.eye(channels)
    mean = cov.mean(axis=2)
    mean /= np.trace(mean, axis1=-2, axis2=-1).clip(1e-9)[..., None, None]
    filters = []
    for band in mean.transpose(1, 0, 2, 3):
        directions = []
        for label in range(classes):
            within = band[labels == label].mean(axis=0)
            outside = band[labels != label].mean(axis=0)
            _, vectors = eigh(within, .85 * (within + outside) + .30 * identity / channels)
            directions.extend(vectors[:, [0, 1, -2, -1]].T)
        filters.append(np.stack(directions, axis=1))
    return np.stack(filters)


def extract_features(covariance_data, baseline, filters):
    power = np.einsum('bcf,nbtcd,bdf->nbtf', filters, covariance_data, filters, optimize=True)
    power /= np.trace(covariance_data, axis1=-2, axis2=-1).clip(1e-9)[..., None]
    log_power = np.log(power.clip(1e-8))
    if baseline is None:
        return log_power.astype(np.float32)
    rest = np.einsum('bcf,nbcd,bdf->nbf', filters, baseline, filters, optimize=True)
    rest /= np.trace(baseline, axis1=-2, axis2=-1).clip(1e-9)[..., None]
    change = log_power - np.log(rest.clip(1e-8))[:, :, None, :]
    return np.concatenate((log_power, change), axis=-1).astype(np.float32)


def reflected(matrix, order):
    return matrix[..., order, :][..., order]


class SpatialClassifier(nn.Module):
    def __init__(self, feature_shape, classes, attention):
        super().__init__()
        bands, windows, width = feature_shape
        self.linear = nn.Linear(bands * windows * width, classes)
        self.attention = attention
        if attention:
            embed_dim = 32
            self.se = BandSqueezeExcitation(bands, width)
            self.project = nn.Linear(width, embed_dim)
            self.positions = nn.Parameter(torch.zeros(1, bands * windows, embed_dim))
            self.encoder = nn.ModuleList(StableMHAFBlock(embed_dim, 4, .25, expansion=2) for _ in range(2))
            self.residual = nn.Sequential(nn.LayerNorm(embed_dim), nn.Flatten(),
                                          nn.Dropout(.3), nn.Linear(bands * windows * embed_dim, classes))

    def forward(self, features):
        linear = self.linear(features.flatten(1))
        if not self.attention:
            return linear
        tokens = self.project(self.se(features)).flatten(1, 2) + self.positions
        previous_attention = None
        for block in self.encoder:
            tokens, previous_attention = block(tokens, previous_attention)
        return linear + .35 * self.residual(tokens)


def score(labels, probability, balanced):
    predicted = probability.argmax(axis=-1)
    recall = [np.mean(predicted[labels == value] == value) for value in np.unique(labels)]
    accuracy = np.mean(recall) if balanced else np.mean(predicted == labels)
    likelihood = np.log(probability[np.arange(len(labels)), labels].clip(1e-9)).mean()
    return float(accuracy), float(likelihood)


@torch.inference_mode()
def predict(model, features, swapped, class_order):
    model.eval()
    direct = model(features).softmax(dim=-1)
    mirror = model(swapped).softmax(dim=-1)[:, class_order]
    return ((direct + mirror) * .5).cpu().numpy()


@torch.inference_mode()
def archived(checkpoint, values):
    model = build_model(checkpoint['model_name'], n_channels=values.shape[2]).to(DEVICE).eval()
    model.load_state_dict(checkpoint['model'])
    normalized = torch.from_numpy(apply_norm_stats(values, checkpoint['norm_stats']))
    return torch.cat([model(batch.to(DEVICE)).softmax(dim=-1).cpu() for batch in normalized.split(64)]).numpy()


def fit_one(task, rest, labels, train, val, test, order, priors, target, *, balanced, seed):
    classes = len(np.unique(labels))
    class_order = [1, 0, *range(2, classes)]
    mirrored = reflected(task, order)
    mirrored_rest = reflected(rest, order) if rest is not None else None
    expanded_train = np.concatenate((task[train], mirrored[train]))
    expanded_y = np.concatenate((labels[train], np.asarray(class_order)[labels[train]]))
    filters = fit_spatial_filters(expanded_train, expanded_y, classes)
    values = extract_features(task, rest, filters)
    swaps = extract_features(mirrored, mirrored_rest, filters)
    fit_values = np.concatenate((values[train], swaps[train]))
    mean = fit_values.mean(axis=0)
    scale = fit_values.std(axis=0).clip(.1)
    direct, flipped = (torch.from_numpy((item - mean) / scale).to(DEVICE) for item in (values, swaps))
    x = torch.cat((direct[train], flipped[train]))
    y = torch.from_numpy(expanded_y).long().to(DEVICE)
    loss_weights = torch.from_numpy((len(expanded_y) / (classes * np.bincount(expanded_y))).astype(np.float32)).to(DEVICE)
    row = {}
    for name, attention in (('fbcnet', False), ('semhaf', True)):
        torch.manual_seed(seed)
        network = SpatialClassifier(values.shape[1:], classes, attention).to(DEVICE)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.06)
        prior = priors.get(name)
        weights = (0., .25, .5, .75, 1.) if prior is not None else (1.,)
        best = (-np.inf, -np.inf)
        for epoch in range(1, 49):
            network.train()
            generator = torch.Generator().manual_seed(seed + epoch)
            for indices in torch.randperm(len(y), generator=generator).split(32):
                optimizer.zero_grad(set_to_none=True)
                values_batch = x[indices] + .08 * torch.randn_like(x[indices])
                loss = F.cross_entropy(network(values_batch), y[indices], weight=loss_weights, label_smoothing=.06)
                loss.backward()
                optimizer.step()
            if epoch in (2, 4, 8, 12, 20, 32, 48):
                probability = predict(network, direct[val], flipped[val], class_order)
                for weight in weights:
                    mixed = probability if prior is None else weight * probability + (1 - weight) * prior[0]
                    fit_score = score(labels[val], mixed, balanced)
                    if fit_score > best:
                        best = fit_score
                        chosen = (epoch, weight, copy.deepcopy(network.state_dict()))
        epoch, weight, state = chosen
        network.load_state_dict(state)
        probability = predict(network, direct[test], flipped[test], class_order)
        mixed = probability if prior is None else weight * probability + (1 - weight) * prior[1]
        row[name] = dict(score=score(labels[test], mixed, balanced)[0],
                         spatial_only=score(labels[test], probability, balanced)[0],
                         validation=best[0], weight=weight, epoch=epoch, predictions=mixed.argmax(-1).tolist())
        torch.save(dict(state={key: value.cpu() for key, value in state.items()},
                        filters=torch.from_numpy(filters), mean=torch.from_numpy(mean), scale=torch.from_numpy(scale),
                        order=order.tolist(), bands=BANDS, classes=classes, attention=attention, seed=seed,
                        weight=weight), target / f'{name}.pt')
    return row


def read_public(tag, session):
    with np.load(Path('data/processed/bcic2a', f'{tag}{session}.npz')) as data:
        keep = ~data['artifact']
        return data['raw_x'][keep], data['y'][keep]


def public_subject(index, target):
    tag = f'A{index:02d}'
    task, y_t = read_public(tag, 'T')
    test, y_e = read_public(tag, 'E')
    train, val = train_test_split(np.arange(len(y_t)), test_size=.2, random_state=42 + index, stratify=y_t)
    priors = {}
    filtered = (make_filter_bank(task[val]), make_filter_bank(test))
    for name, suffix in (('fbcnet', '_fbcnet'), ('semhaf', '')):
        checkpoint = torch.load(ROOT / 'bcic2a' / f'{tag}_tuned{suffix}.pt', map_location='cpu', weights_only=True)
        priors[name] = tuple(archived(checkpoint, part) for part in filtered)
    task = np.concatenate((task, test))
    task = task - task.mean(axis=1, keepdims=True)
    cov, _ = covariance(task)
    heldout = np.arange(len(y_t), len(y_t) + len(y_e))
    row = fit_one(cov, None, np.concatenate((y_t, y_e)), train, val, heldout,
                  reflection(BCIC2A_CHANNEL_NAMES), priors, target, balanced=False, seed=42 + index)
    return dict(subject=tag, labels=y_e.tolist(), **row)


def personal_subject(tag, target):
    trials = collect(tag)
    if not trials:
        return None
    labels = np.asarray([t.label for t in trials])
    belongs_to = np.asarray([t.group for t in trials])
    test = np.flatnonzero([t.day == trials[-1].day for t in trials])
    development = np.flatnonzero([t.day != trials[-1].day for t in trials])
    if np.unique(labels[test]).size < 2 or np.unique(labels[development]).size < 2:
        return None
    for group in reversed(list(dict.fromkeys(belongs_to[development]))):
        train = development[belongs_to[development] != group]
        val = development[belongs_to[development] == group]
        if all(len(part) and np.bincount(labels[part], minlength=2).min() >= 2 for part in (train, val)):
            break
    else:
        return None
    task = np.stack([t.task for t in trials])
    rest = np.stack([t.rest for t in trials])
    task = task - task.mean(axis=1, keepdims=True)
    rest = rest - rest.mean(axis=1, keepdims=True)
    cov, baseline = covariance(task, rest)
    row = fit_one(cov, baseline, labels, train, val, test,
                  reflection(DEFAULT_CHANNEL_NAMES), {}, target, balanced=True, seed=42)
    return dict(subject=tag, labels=labels[test].tolist(), groups=belongs_to[test].tolist(), **row)


def main(dataset):
    torch.set_num_threads(2)
    reports = []
    with threadpool_limits(limits=2):
        subjects = range(1, 10) if dataset == 'bcic2a' else ('S01', 'S02', 'S03', 'S04')
        for index in subjects:
            tag = f'A{index:02d}' if dataset == 'bcic2a' else index
            target = ROOT / dataset / 'spatial_attention' / tag
            target.mkdir(parents=True, exist_ok=True)
            row = public_subject(index, target) if dataset == 'bcic2a' else personal_subject(index, target)
            if row:
                reports.append(row)
                print(tag, {name: (round(row[name]['score'] * 100, 2), row[name]['weight'])
                            for name in ('semhaf', 'fbcnet')}, flush=True)
            else:
                print(tag, 'no two-class cross-day split', flush=True)
    stats = paired_statistics([r['semhaf']['score'] for r in reports], [r['fbcnet']['score'] for r in reports])
    (ROOT / f'{dataset}_spatial_attention.json').write_text(json.dumps(dict(subjects=reports, stats=stats), indent=2),
                                                          encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'personal'))
    main(parser.parse_args().dataset)
