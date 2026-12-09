"""Blend matched neural and covariance decoders using only T validation labels."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import torch

from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats
from evaluate_pooled import paired_statistics, probabilities
from multitime_public import covariances, geometry, kernel, matrix_function, score
from joint_windows import DEVICE, ROOT


KINDS = ('semhaf', 'fbcnet')
WEIGHTS = np.array([(5 - pooled - covariance, pooled, covariance)
                    for pooled in range(6) for covariance in range(4)
                    if pooled + covariance <= 5]) / 5.


def read(dataset, tag, session):
    with np.load(Path('data/processed', dataset, f'{tag}{session}.npz')) as d:
        keep = ~d['artifact']
        return d['raw_x'][keep], d['y'][keep]


def load_weights(dataset, tag, kind):
    suffix = '' if kind == 'semhaf' else '_fbcnet'
    return tuple(torch.load(ROOT / dataset / f'{tag}_{stage}{suffix}.pt', map_location='cpu', weights_only=True)
                 for stage in ('tuned', 'pooled_transfer'))


def neural(raw, weights, classes):
    individual, pooled = weights
    unaligned = apply_norm_stats(make_filter_bank(raw), individual['norm_stats'])
    aligned = make_filter_bank(pooled['whitener'].numpy()[None] @ raw)
    aligned = (aligned - pooled['mean'].numpy()) / pooled['std'].numpy()
    return (probabilities(individual['model'], individual['model_name'], unaligned, classes, DEVICE),
            probabilities(pooled['model'], pooled.get('model_name', 'se_mhaf_conformer_final_logvar'),
                          aligned, classes, DEVICE))


def fit_covariance(train, labels, heldout, kind='multitime', strength=8.):
    fit_distances, val_distances, state = geometry(train, heldout)
    svm = SVC(C=strength, kernel='precomputed', decision_function_shape='ovr')
    svm.fit(kernel(fit_distances, kind), labels)
    return covariance_probabilities(svm, val_distances, kind), dict(svm=svm, geometry=state, kernel=kind)


def covariance_probabilities(svm, distances, kind):
    estimates = svm.decision_function(kernel(distances, kind))
    if estimates.ndim == 1:
        estimates = np.column_stack((-estimates, estimates))
    return softmax(estimates, axis=1)


def reload_covariance(state, cov):
    mapping = state['geometry']
    i, j = np.triu_indices(cov.shape[-1])
    weight = np.where(i == j, 1., np.sqrt(2))
    distances = []
    for values, ref, fit, scale in zip(cov, mapping['references'], mapping['fit_features'], mapping['scales'], strict=True):
        vectors = matrix_function(ref @ values @ ref, np.log)[:, i, j] * weight
        distances.append(euclidean_distances(vectors, fit, squared=True) / scale)
    return covariance_probabilities(state['svm'], np.stack(distances), state['kernel'])


def prepare(dataset, index, classes):
    tag = f'{"A" if classes == 4 else "B"}{index:02d}'
    raw, labels = read(dataset, tag, 'T')
    fit, val = train_test_split(np.arange(len(labels)), test_size=.2, stratify=labels, random_state=42 + index)
    cov = covariances(raw)
    prior_cov, _ = fit_covariance(cov[:, fit], labels[fit], cov[:, val])
    checkpoints = {name: load_weights(dataset, tag, name) for name in KINDS}
    validation = {name: np.stack((*neural(raw[val], ck, classes), prior_cov)) for name, ck in checkpoints.items()}
    return dict(tag=tag, cov=cov, labels=labels, val=val, checkpoints=checkpoints, validation=validation)


def blend(probabilities, weight):
    return np.einsum('i,ijk->jk', weight, probabilities)


def selection(subject, others, kind):
    # Shrink the individual validation score toward the other eight participants.
    def rank(weight):
        local = np.array(score(subject['labels'][subject['val']], blend(subject['validation'][kind], weight)))
        collective = [score(record['labels'][record['val']], blend(record['validation'][kind], weight))
                      for record in others]
        return tuple(.4 * local + .6 * np.mean(collective, axis=0))
    return max(WEIGHTS, key=rank)


def evaluate(dataset, classes, subject, options):
    tag = subject['tag']
    raw, truth = read(dataset, tag, 'E')
    covariance, fit_state = fit_covariance(subject['cov'], subject['labels'], covariances(raw))
    row = dict(subject=tag, labels=truth.tolist())
    for kind, ck in subject['checkpoints'].items():
        parts = np.stack((*neural(raw, ck, classes), covariance))
        p = blend(parts, options[kind])
        row[kind] = dict(accuracy=score(truth, p)[0], weights=options[kind].tolist(), predictions=p.argmax(-1).tolist(),
                         component_accuracies=[score(truth, probs)[0] for probs in parts])
    joblib.dump(fit_state, ROOT / dataset / f'{tag}_ensemble_covariance.joblib', compress=3)
    return row


def verify(dataset, classes):
    output = json.loads((ROOT / f'{dataset}_validation_ensemble.json').read_bytes())
    assert len(output['subjects']) == 9
    for subject in output['subjects']:
        tag = subject['subject']
        raw, truth = read(dataset, tag, 'E')
        np.testing.assert_array_equal(truth, subject['labels'])
        state = joblib.load(ROOT / dataset / f'{tag}_ensemble_covariance.joblib')
        covariance = reload_covariance(state, covariances(raw))
        for kind in KINDS:
            row = subject[kind]
            weight = np.array(row['weights'])
            assert (weight >= 0).all() and np.isclose(weight.sum(), 1.)
            parts = np.stack((*neural(raw, load_weights(dataset, tag, kind), classes), covariance))
            p = blend(parts, weight)
            np.testing.assert_array_equal(p.argmax(-1), row['predictions'])
            assert score(truth, p)[0] == row['accuracy']
        print(tag, 'verified', len(truth), flush=True)


def main(dataset, verify_only):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    classes = 4 if dataset == 'bcic2a' else 2
    rows = []
    with threadpool_limits(limits=2):
        if verify_only:
            verify(dataset, classes)
            return
        prepared = [prepare(dataset, index, classes) for index in range(1, 10)]
        selections = [{name: selection(subject, prepared[:index] + prepared[index + 1:], name)
                       for name in KINDS} for index, subject in enumerate(prepared)]
        for subject, options in zip(prepared, selections, strict=True):
            row = evaluate(dataset, classes, subject, options)
            rows.append(row)
            print(row['subject'], {name: (round(row[name]['accuracy'] * 100, 2), row[name]['weights'])
                                   for name in KINDS}, flush=True)
    stats = paired_statistics([row['semhaf']['accuracy'] for row in rows],
                              [row['fbcnet']['accuracy'] for row in rows])
    (ROOT / f'{dataset}_validation_ensemble.json').write_text(
        json.dumps(dict(subjects=rows, stats=stats), indent=2), encoding='utf-8')
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'bcic2b'))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    main(args.dataset, args.verify)
