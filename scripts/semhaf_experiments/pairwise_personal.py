"""Pretrain left/right pre-cue differential heads, then transfer to LK-Mini trials."""

import argparse
import copy
import json
from pathlib import Path

import mne
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from bci_maze.lk_mini.semhaf import public_channel_indices, load_semhaf_bundle
from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES
from evaluate_pooled import paired_statistics
from pairwise_public import DEVICE, ROOT, PairwiseHead, pair_probabilities
from personal_rest import collect, channel_interpolator, logvar_features, score
from surface_reference import surface_reference


def load_public(tag, session='T'):
    stem = f'{tag}{session}'
    with np.load(Path('data/processed/bcic2a', f'{stem}.npz')) as d:
        eligible = ~d['artifact'] & np.isin(d['y'], (0, 1))
        channels = public_channel_indices(d['channel_names'])
        task = d['raw_x'][eligible][:, channels]
        labels = d['y'][eligible]
    source = mne.io.read_raw_gdf(Path('data/BCIC2a', f'{stem}.gdf'), preload=True, verbose='ERROR')
    starts = np.array([round(event['onset'] * 250) for event in source.annotations
                       if event['description'] == '768'])[eligible]
    continuous = source.get_data(picks=channels) * 1e6
    check = np.stack([continuous[:, start + 500:start + 1500] for start in starts]).astype(np.float32)
    np.testing.assert_array_equal(np.nan_to_num(check), task)
    rest = np.stack([continuous[:, start:start + 500] for start in starts]).astype(np.float32)
    return task, np.nan_to_num(rest), labels


def delta_features(bundle, task, rest):
    source_fbc, source_se, _, delta = logvar_features(bundle, task, rest)
    return delta.reshape(-1, 9, 4, 32), source_fbc, source_se


def normalize(values, fit):
    mean = values[fit].mean(0)
    sd = values[fit].std(0).clip(.15)
    return ((values - mean) / sd).clip(-6, 6), mean, sd


def train_epoch(model, x, y, optimizer, class_weight, generator):
    model.train()
    for indices in torch.randperm(len(x), generator=generator).split(32):
        optimizer.zero_grad(set_to_none=True)
        values = x[indices]
        logits = model(values + .10 * torch.randn_like(values)).flatten()
        target = y[indices]
        loss = F.binary_cross_entropy_with_logits(logits, .04 + .92 * target.float(), weight=class_weight[target])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()


def predict(model, x):
    right = pair_probabilities(model, x)[:, 0]
    return np.column_stack((1. - right, right))


def weights(y):
    return (len(y) / (2 * torch.bincount(y))).float()


def train_public(source, examples, suffix=''):
    train_x = torch.from_numpy(np.concatenate([x for x, _ in examples[:-1]])).to(DEVICE)
    train_y = torch.from_numpy(np.concatenate([y for _, y in examples[:-1]])).long().to(DEVICE)
    heldout, heldout_y = examples[-1]
    heldout_x = torch.from_numpy(heldout).to(DEVICE)
    models = {}
    for kind in ('fbcnet', 'semhaf'):
        torch.manual_seed(42)
        model = PairwiseHead(source if kind == 'semhaf' else None, pairs=1).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00075, weight_decay=.06)
        best = (-1., -np.inf)
        for epoch in range(1, 21):
            generator = torch.Generator().manual_seed(42 + epoch)
            train_epoch(model, train_x, train_y, optimizer, weights(train_y), generator)
            p = predict(model, heldout_x)
            result = score(heldout_y, p)
            if result > best:
                best = result
                best_epoch = epoch
                state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        model.load_state_dict(state)
        models[kind] = model
        path = ROOT / 'personal' / f'public_pairwise_{kind}{suffix}.pt'
        torch.save(dict(model=state, validation_balanced_accuracy=best[0], epoch=best_epoch), path)
        print('public validation', kind, best_epoch, round(best[0] * 100, 2), flush=True)
    return models


def evaluate(subject, trials, source, models, *, reference=None, suffix=''):
    if not trials:
        return None
    dates = np.array([trial.day for trial in trials])
    truth = np.array([trial.label for trial in trials])
    fit, test = dates < dates[-1], dates == dates[-1]
    if any(np.unique(truth[mask]).size < 2 for mask in (fit, test)):
        return None
    task = np.stack([trial.task for trial in trials])
    rest = np.stack([trial.rest for trial in trials])
    feature, fbcnet, semhaf = delta_features(source, task, rest)
    if reference is not None:
        feature, _, _ = delta_features(source, reference @ task, reference @ rest)
    x, mean, sd = normalize(feature, fit)
    train_x = torch.from_numpy(x[fit]).to(DEVICE)
    test_x = torch.from_numpy(x[test]).to(DEVICE)
    train_y = torch.from_numpy(truth[fit]).long().to(DEVICE)
    p = {'direct_fbcnet': fbcnet[test], 'direct_semhaf': semhaf[test]}
    for name, public in models.items():
        torch.manual_seed(42)
        model = copy.deepcopy(public)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00015, weight_decay=.06)
        class_weight = weights(train_y)
        p[f'public_{name}'] = predict(model, test_x)
        for epoch in range(1, 9):
            generator = torch.Generator().manual_seed(42 + epoch)
            train_epoch(model, train_x, train_y, optimizer, class_weight, generator)
        p[f'personal_{name}'] = predict(model, test_x)
        torch.save(dict(model={key: tensor.cpu() for key, tensor in model.state_dict().items()},
                        mean=torch.from_numpy(mean), sd=torch.from_numpy(sd), epochs=8,
                        surface_reference=torch.from_numpy(reference) if reference is not None else None),
                   ROOT / 'personal' / f'{subject}_pairwise_{name}{suffix}.pt')
    return dict(subject=subject, test_groups=[trial.group for trial, use in zip(trials, test) if use],
                fit_n=int(fit.sum()), labels=truth[test].tolist(),
                scores={name: dict(balanced_accuracy=score(truth[test], value)[0],
                                   predictions=value.argmax(-1).tolist()) for name, value in p.items()})


def main(surface_laplacian):
    torch.set_num_threads(2)
    source = load_semhaf_bundle('outputs/pretrained/lk_semhaf16.pt', device='cpu')
    repair = channel_interpolator()
    reference = surface_reference(DEFAULT_CHANNEL_NAMES) if surface_laplacian else None
    suffix = '_surface' if surface_laplacian else ''
    results = []
    with threadpool_limits(limits=2):
        examples = []
        for index in range(1, 10):
            task, rest, labels = load_public(f'A{index:02d}')
            if reference is not None:
                task, rest = reference @ task, reference @ rest
            feature, _, _ = delta_features(source, task, rest)
            # Each training subject is normalized using only its own T session.
            normalized, _, _ = normalize(feature, slice(None))
            examples.append((normalized, labels))
        models = train_public(source.model, examples, suffix)
        for subject in ('S01', 'S02', 'S03', 'S04'):
            row = evaluate(subject, collect(subject, repair=repair), source, models,
                           reference=reference, suffix=suffix)
            if row:
                results.append(row)
                print(subject, len(row['labels']), {k: round(v['balanced_accuracy'] * 100, 2)
                                                    for k, v in row['scores'].items()}, flush=True)
            else:
                print(subject, 'no qualifying cross-day split', flush=True)
    stats = paired_statistics([r['scores']['personal_semhaf']['balanced_accuracy'] for r in results],
                              [r['scores']['personal_fbcnet']['balanced_accuracy'] for r in results])
    (ROOT / 'personal' / f'pairwise_transfer{suffix}.json').write_text(
        json.dumps(dict(subjects=results, stats=stats), indent=2), encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface-laplacian', action='store_true')
    main(parser.parse_args().surface_laplacian)
