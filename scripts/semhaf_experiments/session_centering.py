"""Measure offline BCIC 2a pseudo-label calibration after centering tangent features."""

import argparse
import json

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits
import torch

from evaluate_pooled import paired_statistics
from multitime_public import covariances, matrix_function, score
from public_ensemble import KINDS, ROOT, blend, fit_covariance, neural, prepare, read
from self_training import OPTIONS, candidates, infer, supervised_only


AMOUNTS = (0., .5, 1.)
OUTPUT = ROOT / 'bcic2a_session_centering.json'


def kernels(source, target):
    count = source.shape[1]
    shape = (count + target.shape[1],) * 2
    grams = {amount: np.zeros(shape) for amount in AMOUNTS}
    tri = np.triu_indices(source.shape[-1])
    pair_indices = np.triu_indices(count, k=1)
    triangle_weights = np.where(tri[0] == tri[1], 1., np.sqrt(2))
    whitening = matrix_function(source.mean(axis=1), lambda data: data ** -.5)
    for fit, query, space in zip(source, target, whitening, strict=True):
        matrices = np.concatenate((fit, query))
        vectors = matrix_function(space @ matrices @ space, np.log)[:, tri[0], tri[1]] * triangle_weights
        shift = vectors[count:].mean(axis=0) - vectors[:count].mean(axis=0)
        source_distance = euclidean_distances(vectors[:count], squared=True)
        scale = np.median(source_distance[pair_indices]).clip(1e-8)
        for amount, gram in grams.items():
            adjusted = np.concatenate((vectors[:count], vectors[count:] - amount * shift))
            gram += np.exp(-euclidean_distances(adjusted, squared=True) / scale)
    return {amount: gram / len(source) for amount, gram in grams.items()}


def validation(subject, weights):
    labels, val = subject['labels'], subject['val']
    fit = np.setdiff1d(np.arange(len(labels)), val)
    train = subject['cov']
    matrices = kernels(train[:, fit], train[:, val])
    observed = {}
    for kind in KINDS:
        prior = blend(subject['validation'][kind], weights[kind])
        observed[kind] = {}
        for amount, gram in matrices.items():
            choices = candidates(gram, labels[fit], prior)
            observed[kind][amount] = [score(labels[val], infer(prior, choices, option)[0]) for option in OPTIONS]
    return observed


def choose(observed):
    options = {}
    for kind in KINDS:
        scores = {(amount, index): observation for amount, candidates in observed[kind].items()
                  for index, observation in enumerate(candidates)}
        options[kind] = {}
        for name, allowed in (('identity', (0.,)), ('selected', AMOUNTS), ('centered', AMOUNTS[1:])):
            indices = range(1 if name == 'centered' else 0, len(OPTIONS))
            amount, index = max(((amount, index) for amount in allowed for index in indices), key=scores.get)
            options[kind][name] = dict(amount=amount, option=list(OPTIONS[index]),
                                       validation_accuracy=scores[amount, index][0],
                                       validation_log_probability=scores[amount, index][1])
    return options


def evaluate(subject, original, options, weights):
    raw, truth = read('bcic2a', subject['tag'], 'E')
    np.testing.assert_array_equal(truth, original['labels'])
    train, labels = subject['cov'], subject['labels']
    target = covariances(raw)
    covariance, _ = fit_covariance(train, labels, target)
    matrices = kernels(train, target)
    row = dict(subject=subject['tag'], labels=truth.tolist())
    for kind in KINDS:
        prior = blend(np.stack((*neural(raw, subject['checkpoints'][kind], 4), covariance)), weights[kind])
        np.testing.assert_array_equal(prior.argmax(-1), original[kind]['predictions'])
        alternatives = {amount: candidates(gram, labels, prior) for amount, gram in matrices.items()}
        row[kind] = {}
        for name, setting in options[kind].items():
            amount, option = setting['amount'], setting['option']
            predicted, added = infer(prior, alternatives[amount], option)
            supervised = supervised_only(matrices[amount], labels, prior, option)
            row[kind][name] = dict(accuracy=score(truth, predicted)[0], predictions=predicted.argmax(-1).tolist(),
                                   prior_accuracy=score(truth, prior)[0], pseudo_count=len(added),
                                   supervised_accuracy=score(truth, supervised)[0])
    return row


def main(verify):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    original = json.loads((ROOT / 'bcic2a_validation_ensemble.json').read_bytes())['subjects']
    weights = [{kind: np.array(row[kind]['weights']) for kind in KINDS} for row in original]
    with threadpool_limits(limits=2):
        subjects = [prepare('bcic2a', index, 4) for index in range(1, 10)]
        if verify:
            prior = json.loads(OUTPUT.read_bytes())
            options = prior['settings']
        else:
            options = {sub['tag']: choose(validation(sub, weight))
                       for sub, weight in zip(subjects, weights, strict=True)}
        rows = []
        for subject, archive, weight in zip(subjects, original, weights, strict=True):
            row = evaluate(subject, archive, options[subject['tag']], weight)
            rows.append(row)
            print(row['subject'], {kind: {key: round(value['accuracy'] * 100, 2) for key, value in row[kind].items()}
                                   for kind in KINDS}, flush=True)
    comparison = {}
    for name in options[subjects[0]['tag']]['semhaf']:
        se, fbc = ([row[kind][name]['accuracy'] for row in rows] for kind in KINDS)
        comparison[name] = paired_statistics(se, fbc)
    report = dict(settings=options, comparison=comparison, subjects=rows)
    if verify:
        assert report == prior
        print('BCIC 2a predictions reproduced.')
    else:
        OUTPUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(comparison, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
