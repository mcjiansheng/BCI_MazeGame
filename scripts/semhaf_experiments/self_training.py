"""Evaluate confidence-gated, leave-one-out pseudo-label calibration."""

import argparse
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits
import torch

from evaluate_pooled import paired_statistics
from multitime_public import covariances, matrix_function
from personal_rest import channel_interpolator, fit_head, load_semhaf_bundle, logvar_features
from personal_timing import paired_trials
from public_ensemble import (KINDS, ROOT, blend, fit_covariance, neural, prepare, read)
from joint_windows import rank


OPTIONS = [(None, 0.)] + [(threshold, weight) for threshold in (.55, .7, .85)
                         for weight in (.25, .5, .75)]


def covariance_kernel(train, unlabeled):
    channels = train.shape[-1]
    i, j = np.triu_indices(channels)
    triangle_weight = np.where(i == j, 1., np.sqrt(2))
    references = matrix_function(train.mean(axis=1), lambda data: data ** -.5)
    gram = np.zeros((train.shape[1] + unlabeled.shape[1],) * 2)
    for fit, target, space in zip(train, unlabeled, references, strict=True):
        windows = np.concatenate((fit, target), axis=0)
        projected = matrix_function(space @ windows @ space, np.log)
        vectors = projected[:, i, j] * triangle_weight
        distances = euclidean_distances(vectors, squared=True)
        upper = np.triu_indices(len(fit), k=1)
        scale = np.median(distances[:len(fit), :len(fit)][upper]).clip(1e-8)
        gram += np.exp(-distances / scale)
    return gram / len(train)


def predictions(gram, labels, prior, threshold):
    test = np.arange(len(labels), len(gram))
    classes = prior.shape[-1]
    confident = prior.max(1) >= threshold
    selected = np.flatnonzero(confident)
    fit = np.r_[np.arange(len(labels)), test[selected]]
    targets = np.concatenate((np.eye(classes)[labels], prior[selected]), axis=0)
    penalties = np.r_[np.full(len(labels), .25), np.full(len(selected), 1.)]
    regularized = gram[np.ix_(fit, fit)] + np.diag(penalties)
    factor = cho_factor(regularized)
    coefficients = cho_solve(factor, targets)
    logits = gram[np.ix_(test, fit)] @ coefficients
    if len(selected):
        # A pseudo-label must never directly determine its own new prediction.
        inverse_diagonal = np.diag(cho_solve(factor, np.eye(len(fit))))[len(labels):]
        logits[selected] = targets[len(labels):] - coefficients[len(labels):] / inverse_diagonal[:, None]
    return softmax(4 * logits, axis=-1), selected.tolist()


def candidates(gram, labels, prior):
    options = {None: (prior, [])}
    for threshold in (.55, .7, .85):
        options[threshold] = predictions(gram, labels, prior, threshold)
    return options


def infer(prior, alternatives, option):
    threshold, weight = option
    posterior, selected = alternatives[threshold]
    return (1 - weight) * prior + weight * posterior, selected


def output(labels, prior, alternative, selected, option, supervised, *, balanced):
    return dict(accuracy=rank(labels, alternative, balanced)[0], prior_accuracy=rank(labels, prior, balanced)[0],
                supervised_only_accuracy=rank(labels, supervised, balanced)[0],
                option=option, pseudo_indices=selected, pseudo_classes=prior[selected].argmax(-1).tolist(),
                predictions=alternative.argmax(-1).tolist(), prior_predictions=prior.argmax(-1).tolist(),
                supervised_only_predictions=supervised.argmax(-1).tolist(),
                probabilities=alternative.tolist())


def supervised_only(gram, labels, prior, option):
    _, weight = option
    if not weight:
        return prior
    posterior, _ = predictions(gram, labels, prior, np.inf)
    return (1 - weight) * prior + weight * posterior


def public_subject(dataset, classes, index, ensemble):
    subject = prepare(dataset, index, classes)
    tag = subject['tag']
    val = subject['val']
    labels = subject['labels']
    fit = np.setdiff1d(np.arange(len(labels)), val)
    train = subject['cov']
    validation = covariance_kernel(train[:, fit], train[:, val])
    prior_val = {name: blend(subject['validation'][name], np.array(ensemble[name]['weights'])) for name in KINDS}
    validation_scores = {}
    for name, prior in prior_val.items():
        options = candidates(validation, labels[fit], prior)
        validation_scores[name] = [rank(labels[val], infer(prior, options, option)[0], classes == 2)
                                   for option in OPTIONS]
    selected = {name: OPTIONS[max(range(len(OPTIONS)), key=validation_scores[name].__getitem__)] for name in KINDS}
    raw, truth = read(dataset, tag, 'E')
    target = covariances(raw)
    covariance, _ = fit_covariance(train, labels, target)
    graph = covariance_kernel(train, target)
    row = dict(subject=tag, labels=truth.tolist())
    for name in KINDS:
        parts = np.stack((*neural(raw, subject['checkpoints'][name], classes), covariance))
        prior = blend(parts, np.array(ensemble[name]['weights']))
        np.testing.assert_array_equal(prior.argmax(-1), ensemble[name]['predictions'])
        option = selected[name]
        alternatives = {None: (prior, [])} if option[0] is None else {
            option[0]: predictions(graph, labels, prior, option[0])
        }
        predicted, pseudo = infer(prior, alternatives, option)
        supervised = supervised_only(graph, labels, prior, option)
        row[name] = output(truth, prior, predicted, pseudo, option, supervised, balanced=False)
    return row, validation_scores


def personal_subject(subject, bundle, repair, option):
    _, trials, _ = paired_trials(subject, repair)
    if not trials:
        return
    development = np.array([trial.day < trials[-1].day for trial in trials])
    holdout = ~development
    labels = np.array([trial.label for trial in trials])
    if any(np.unique(labels[part]).size < 2 for part in (development, holdout)):
        return
    raw = np.stack([trial.task for trial in trials])
    rest = np.stack([trial.rest for trial in trials])
    _, _, _, logvar, attention = logvar_features(bundle, raw, rest, attention_features=True)
    cov = covariances(raw)
    kernel = covariance_kernel(cov[:, development], cov[:, holdout])
    truth = labels[holdout]
    row = dict(subject=subject, labels=truth.tolist(), fit_n=int(development.sum()))
    for name, feature in [('fbcnet', logvar), ('semhaf', attention)]:
        head = fit_head(feature, labels, development, .05)
        prior = head.predict_proba(feature[holdout])
        alternative, selected = predictions(kernel, labels[development], prior, option[0])
        result, _ = infer(prior, {option[0]: (alternative, selected)}, option)
        supervised = supervised_only(kernel, labels[development], prior, option)
        row[name] = output(truth, prior, result, selected, option, supervised, balanced=True)
    return row


def report(dataset, rows, **metadata):
    differences = paired_statistics([r['semhaf']['accuracy'] for r in rows], [r['fbcnet']['accuracy'] for r in rows])
    (ROOT / f'{dataset}_self_training.json').write_text(
        json.dumps(dict(subjects=rows, stats=differences, **metadata), indent=2), encoding='utf-8')
    print(dataset, differences, flush=True)


def main(dataset):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    classes = 4 if dataset == 'bcic2a' else 2
    ensemble = json.loads((ROOT / f'{dataset}_validation_ensemble.json').read_bytes())['subjects']
    rows, dev = [], []
    with threadpool_limits(limits=2):
        for index, subject in enumerate(ensemble, 1):
            row, score = public_subject(dataset, classes, index, subject)
            rows.append(row)
            dev.extend(score.values())
            print(row['subject'], {name: (round(row[name]['accuracy'] * 100, 2), len(row[name]['pseudo_indices']))
                                   for name in KINDS}, flush=True)
        report(dataset, rows)
        if dataset == 'bcic2b':
            mean_score = np.mean(dev, axis=0)
            active = OPTIONS[max(range(1, len(OPTIONS)), key=lambda i: tuple(mean_score[i]))]
            bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
            repair = channel_interpolator()
            rows = []
            for tag in ('S01', 'S02', 'S03', 'S04'):
                row = personal_subject(tag, bundle, repair, active)
                if row:
                    rows.append(row)
                    print(tag, {name: (round(row[name]['accuracy'] * 100, 2), len(row[name]['pseudo_indices']))
                                for name in KINDS}, flush=True)
            report('personal', rows, public_selected_option=active)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'bcic2b'))
    main(parser.parse_args().dataset)
