"""Fuse an individual decoder with time-resolved filter-bank covariance features."""

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.special import softmax
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT


DATASET = 'bcic2a'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BANDS = ((7, 12), (10, 16), (15, 22), (20, 30), (7, 30))
WINDOWS = (slice(0, 1000), slice(125, 625), slice(375, 875))


def read(subject, session):
    with np.load(Path('data/processed', DATASET, f'{subject}{session}.npz')) as data:
        keep = ~data['artifact']
        return data['raw_x'][keep], data['y'][keep]


def covariances(epochs):
    matrices = []
    for band in BANDS:
        sos = butter(4, band, btype='bandpass', fs=250, output='sos')
        filtered = sosfiltfilt(sos, epochs, axis=-1)
        for window in WINDOWS:
            values = filtered[..., window]
            cov = values @ values.swapaxes(-1, -2) / values.shape[-1]
            scale = np.trace(cov, axis1=-2, axis2=-1) / cov.shape[-1]
            matrices.append(.98 * cov + .02 * scale[:, None, None] * np.eye(cov.shape[-1]))
    return np.stack(matrices)


def matrix_function(matrix, transform):
    eigenvalues, vectors = np.linalg.eigh(matrix)
    return ((vectors * transform(eigenvalues.clip(1e-10))[..., None, :])
            @ vectors.swapaxes(-1, -2))


def geometry(train_covariances, other_covariances):
    channels = train_covariances.shape[-1]
    row, column = np.triu_indices(channels)
    weights = np.where(row == column, 1., np.sqrt(2))
    references = matrix_function(train_covariances.mean(axis=1), lambda values: values ** -.5)
    feature = lambda cov, ref: matrix_function(ref @ cov @ ref, np.log)[:, row, column] * weights
    fit_features = []
    scales = []
    fit_distances, other_distances = [], []
    for train, other, ref in zip(train_covariances, other_covariances, references):
        fit = feature(train, ref)
        heldout = feature(other, ref)
        distance = euclidean_distances(fit, squared=True)
        scale = np.median(distance[np.triu_indices(len(train), k=1)]).clip(1e-8)
        fit_features.append(fit)
        scales.append(scale)
        fit_distances.append(distance / scale)
        other_distances.append(euclidean_distances(heldout, fit, squared=True) / scale)
    return (np.stack(fit_distances), np.stack(other_distances),
            dict(references=references, fit_features=np.stack(fit_features), scales=np.array(scales)))


def kernel(distances, kind):
    if kind == 'full':
        distances = distances[::len(WINDOWS)]
    return np.exp(-distances).mean(axis=0)


def score(labels, probabilities):
    return (float(np.mean(probabilities.argmax(-1) == labels)),
            float(np.log(probabilities[np.arange(len(labels)), labels].clip(1e-8)).mean()))


@torch.inference_mode()
def neural_probabilities(checkpoint, filtered):
    bundle = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = build_model(bundle['model_name'], n_channels=filtered.shape[-2], n_classes=4).to(DEVICE)
    model.load_state_dict(bundle['model'])
    model.eval()
    values = torch.from_numpy(apply_norm_stats(filtered, bundle['norm_stats']))
    return torch.cat([model(batch.to(DEVICE)).softmax(-1).cpu() for batch in values.split(48)]).numpy()


def evaluate(index):
    subject = f'A{index:02d}'
    raw, labels = read(subject, 'T')
    fit, val = train_test_split(np.arange(len(labels)), test_size=.2,
                                random_state=42 + index, stratify=labels)
    checkpoints = {'semhaf': ROOT / DATASET / f'{subject}_tuned.pt',
                   'fbcnet': ROOT / DATASET / f'{subject}_tuned_fbcnet.pt'}
    filtered = make_filter_bank(raw[val])
    probabilities_val = {key: neural_probabilities(path, filtered) for key, path in checkpoints.items()}
    cov = covariances(raw)
    train_dist, val_dist, _ = geometry(cov[:, fit], cov[:, val])
    candidates = {}
    strengths = (.5, 2., 8., 32.)
    for kind in ('full', 'multitime'):
        train_kernel, val_kernel = kernel(train_dist, kind), kernel(val_dist, kind)
        for strength in strengths:
            model = SVC(C=strength, kernel='precomputed', decision_function_shape='ovr')
            model.fit(train_kernel, labels[fit])
            candidates[kind, strength] = softmax(model.decision_function(val_kernel), axis=-1)
    options = {}
    for name, prob in probabilities_val.items():
        options[name] = max(((kind, strength, weight) for kind, strength in candidates
                             for weight in (0., .25, .5, .75, 1.)),
                            key=lambda pair: score(labels[val], (1 - pair[2]) * prob
                                                   + pair[2] * candidates[pair[:2]]))

    test_raw, truth = read(subject, 'E')
    test_filtered = make_filter_bank(test_raw)
    train_dist, test_dist, fit_state = geometry(cov, covariances(test_raw))
    measured = {}
    for name, (kind, strength, weight) in options.items():
        model = SVC(C=strength, kernel='precomputed', decision_function_shape='ovr')
        model.fit(kernel(train_dist, kind), labels)
        cov_prob = softmax(model.decision_function(kernel(test_dist, kind)), axis=-1)
        deep_prob = neural_probabilities(checkpoints[name], test_filtered)
        combined = (1 - weight) * deep_prob + weight * cov_prob
        measured[name] = dict(accuracy=score(truth, combined)[0], options=[kind, strength, weight],
                              covariance_accuracy=score(truth, cov_prob)[0],
                              predictions=combined.argmax(-1).tolist())
        joblib.dump(dict(geometry=fit_state, bands=BANDS, windows=WINDOWS, kernel=kind, svc=model,
                         weight=weight, neural_checkpoint=checkpoints[name].name),
                    ROOT / DATASET / f'{subject}_multitime_{name}.joblib', compress=3)
    return dict(subject=subject, labels=truth.tolist(), **measured)


def main():
    torch.set_num_threads(2)
    rows = []
    with threadpool_limits(limits=2):
        for index in range(1, 10):
            row = evaluate(index)
            rows.append(row)
            print(row['subject'], {key: (round(row[key]['accuracy'] * 100, 2), row[key]['options'])
                                   for key in ('semhaf', 'fbcnet')}, flush=True)
            (ROOT / f'{DATASET}_multitime.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print({key: np.mean([row[key]['accuracy'] for row in rows]) for key in ('semhaf', 'fbcnet')})


if __name__ == '__main__':
    main()
