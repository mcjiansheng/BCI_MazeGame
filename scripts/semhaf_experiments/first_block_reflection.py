"""Use reflected left/right features for first-block personal calibration."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES
from pairwise_personal import load_public
from personal_rest import channel_interpolator, fit_head, load_semhaf_bundle, score
from personal_timing import ROOT, paired_trials
from same_day_calibration import METHODS, OPTIONS, chronological, encode, full_classes, measure, summarize
from spatial_attention import reflection


OUTPUT = ROOT / 'personal' / 'first_block_reflection.json'
WEIGHTS = (0., .25, .5, .75, 1.)


def representations(bundle, task, rest):
    mirror = reflection(DEFAULT_CHANNEL_NAMES)
    original, _ = encode(bundle, task, rest)
    flipped, _ = encode(bundle, task[:, mirror], rest[:, mirror])
    return original, {kind: original[kind] - flipped[kind] for kind in METHODS}


def symmetric_classifier(features, labels, support, penalty):
    x = features[support]
    y = labels[support]
    return fit_head(np.concatenate((x, -x)), np.concatenate((y, 1 - y)), slice(None), penalty)


def choose(bundle, base):
    scores = {(kind, c, w): [] for kind in METHODS for c in OPTIONS for w in WEIGHTS}
    folds = 0
    for tag in ('A08', 'A09'):
        task, rest, labels = load_public(tag)
        with np.load(Path('data/processed/bcic2a', f'{tag}T.npz')) as data:
            keep = ~data['artifact'] & np.isin(data['y'], (0, 1))
            np.testing.assert_array_equal(labels, data['y'][keep])
        runs = np.flatnonzero(keep) // 48
        original, antisymmetric = representations(bundle, task, rest)
        for run in np.unique(runs)[:-1]:
            test = runs > run
            for shots in (1, 3, 5):
                fit = np.concatenate([np.flatnonzero((runs == run) & (labels == label))[:shots] for label in (0, 1)])
                if not all(full_classes(labels, part) for part in (fit, test)):
                    continue
                folds += 1
                for kind in METHODS:
                    c = base['regularization'][kind]
                    prior = fit_head(original[kind], labels, fit, c).predict_proba(original[kind][test])
                    features = antisymmetric[kind]
                    for penalty in OPTIONS:
                        p = symmetric_classifier(features, labels, fit, penalty).predict_proba(features[test])
                        for weight in WEIGHTS:
                            predicted = (1 - weight) * prior + weight * p
                            scores[kind, penalty, weight].append(score(labels[test], predicted))
    average = {key: tuple(np.mean(values, axis=0)) for key, values in scores.items()}
    settings = {}
    for kind in METHODS:
        settings[kind] = {}
        for mode, weights in (('selected', WEIGHTS), ('reflection', WEIGHTS[1:])):
            key = max(((kind, penalty, weight) for penalty in OPTIONS for weight in weights), key=average.__getitem__)
            _, penalty, weight = key
            settings[kind][mode] = dict(penalty=penalty, weight=weight, validation_accuracy=average[key][0])
    return settings, folds


def run(bundle, base, settings, verify):
    repair = channel_interpolator()
    rows = []
    for subject in sorted({row['subject'] for row in base['days']}):
        _, trials, _ = paired_trials(subject, repair)
        trials = sorted(trials, key=chronological)
        task, rest = (np.stack([getattr(t, name) for t in trials]) for name in ('task', 'rest'))
        labels = np.array([t.label for t in trials])
        groups = np.array([t.group for t in trials])
        _, antisymmetric = representations(bundle, task, rest)
        for old in base['days']:
            if old['subject'] != subject:
                continue
            fit = groups == old['calibration_group']
            test = np.isin(groups, old['test_groups'])
            truth = labels[test]
            np.testing.assert_array_equal(truth, old['labels'])
            ids = [dict(group=t.group, index=t.index) for t, keep in zip(trials, test, strict=True) if keep]
            assert ids == old['test_trial_ids'] and fit.sum() == old['calibration_n'] and not np.any(fit & test)
            day = old['day']
            metrics = {}
            for kind, features in antisymmetric.items():
                prior = np.array(old['metrics'][kind]['same_day']['probabilities'])
                metrics[kind] = {'same_day': measure(truth, prior)}
                for mode, option in settings[kind].items():
                    path = OUTPUT.parent / f'{subject}_{day}_{kind}_{mode}_reflection.joblib'
                    if verify:
                        model = joblib.load(path)
                    else:
                        model = symmetric_classifier(features, labels, fit, option['penalty'])
                        joblib.dump(model, path, compress=3)
                    p = model.predict_proba(features[test])
                    np.testing.assert_allclose(p[:, ::-1], model.predict_proba(-features[test]), atol=1e-7)
                    w = option['weight']
                    metrics[kind][mode] = measure(truth, (1 - w) * prior + w * p)
            rows.append(dict(subject=subject, day=day, calibration_n=int(fit.sum()), labels=truth.tolist(),
                             test_trial_ids=ids, metrics=metrics))
            print(subject, day, {k: {mode: round(entry['balanced_accuracy'] * 100, 2)
                                    for mode, entry in modes.items()} for k, modes in metrics.items()}, flush=True)
    return rows


def main(verify):
    torch.set_num_threads(2)
    base = json.loads((OUTPUT.parent / 'same_day_calibration.json').read_bytes())
    bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
    with threadpool_limits(limits=2):
        if verify:
            previous = json.loads(OUTPUT.read_bytes())
            settings, folds = previous['settings'], previous['development_splits']
        else:
            settings, folds = choose(bundle, base)
        rows = run(bundle, base, settings, verify)
    stats = {mode: summarize(rows, mode) for mode in ('same_day', 'selected', 'reflection')}
    report = dict(settings=settings, development_splits=folds, days=rows, comparison=stats)
    if verify:
        assert report == previous
        print('Reloaded reflected classifiers reproduced all predictions.')
    else:
        OUTPUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(settings)
    print({mode: item['stats'] for mode, item in stats.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
