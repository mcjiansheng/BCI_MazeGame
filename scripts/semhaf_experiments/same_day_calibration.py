"""Compare supervised first-block calibration on later blocks of the same day."""

from collections import Counter
import json
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
import torch

from evaluate_pooled import paired_statistics
from pairwise_personal import load_public
from personal_rest import channel_interpolator, fit_head, load_semhaf_bundle, logvar_features, score
from personal_timing import ROOT, paired_trials


OPTIONS = (.005, .05, .5)
METHODS = ('semhaf', 'fbcnet')


def encode(bundle, task, rest):
    direct_fbc, direct_se, _, logvar, attention = logvar_features(bundle, task, rest, attention_features=True)
    return {'semhaf': attention, 'fbcnet': logvar}, {'semhaf': direct_se, 'fbcnet': direct_fbc}


def full_classes(labels, indices):
    return np.bincount(labels[indices], minlength=2).min() > 0


def choose_regularization(bundle):
    development = []
    # The original public bundle trained on A01–A07. A08 and A09 were validation participants.
    for tag in ('A08', 'A09'):
        task, rest, labels = load_public(tag)
        with np.load(Path('data/processed/bcic2a', f'{tag}T.npz')) as data:
            valid = ~data['artifact'] & np.isin(data['y'], (0, 1))
            # 288 original trials are stored in six consecutive 48-trial runs.
            runs = np.arange(len(valid))[valid] // 48
            np.testing.assert_array_equal(labels, data['y'][valid])
        features, _ = encode(bundle, task, rest)
        for run in range(5):
            fit, test = runs == run, runs > run
            if full_classes(labels, fit) and full_classes(labels, test):
                development.append((features, labels, fit, test))
    candidates = {}
    for kind in METHODS:
        for strength in OPTIONS:
            observed = []
            for features, labels, fit, test in development:
                classifier = fit_head(features[kind], labels, fit, strength)
                p = classifier.predict_proba(features[kind][test])
                observed.append(score(labels[test], p))
            candidates[kind, strength] = tuple(float(v) for v in np.mean(observed, axis=0))
    chosen = {kind: max(OPTIONS, key=lambda strength: candidates[kind, strength]) for kind in METHODS}
    return chosen, len(development)


def chronological(trial):
    filename, block = trial.group.rsplit(':', 1)
    time = re.search(r'20\d{6}-(\d{6})(?:-|\.npz)', filename).group(1)
    return trial.day, time, int(block), trial.index


def measure(labels, probabilities):
    prediction = probabilities.argmax(axis=1)
    return dict(balanced_accuracy=score(labels, probabilities)[0], correct=int(np.sum(prediction == labels)),
                predictions=prediction.tolist(), probabilities=probabilities.tolist())


def one_day(subject, date, trials, labels, embeddings, direct, regularization):
    dates = np.array([trial.day for trial in trials])
    groups = np.array([trial.group for trial in trials])
    day_groups = list(dict.fromkeys(groups[dates == date]))
    if len(day_groups) < 2:
        return None
    first = groups == day_groups[0]
    test = (dates == date) & ~first
    if not all(full_classes(labels, mask) for mask in (first, test)):
        return None
    record = dict(subject=subject, day=date, calibration_n=int(first.sum()), test_n=int(test.sum()),
                  calibration_group=day_groups[0], test_groups=day_groups[1:], labels=labels[test].tolist(),
                  test_trial_ids=[dict(group=t.group, index=t.index) for t, keep in zip(trials, test, strict=True) if keep],
                  metrics={})
    older = dates < date
    for kind in METHODS:
        values, strength = embeddings[kind], regularization[kind]
        p = {'direct': direct[kind][test]}
        for name, fit in [('same_day', first), ('cross_day', older), ('both', older | first)]:
            if not full_classes(labels, fit):
                continue
            model = fit_head(values, labels, fit, strength)
            p[name] = model.predict_proba(values[test])
            joblib.dump(model, ROOT / 'personal' / f'{subject}_{date}_{kind}_{name}_calibration.joblib', compress=3)
        record['metrics'][kind] = {name: measure(labels[test], probability) for name, probability in p.items()}
    return record


def run(bundle, regularization):
    repair = channel_interpolator()
    rows = []
    for subject in ('S01', 'S02', 'S03', 'S04'):
        _, corrected, _ = paired_trials(subject, repair)
        if not corrected:
            continue
        trials = sorted(corrected, key=chronological)
        labels = np.array([trial.label for trial in trials])
        task, rest = [np.stack([getattr(trial, name) for trial in trials]) for name in ('task', 'rest')]
        embeddings, direct = encode(bundle, task, rest)
        for date in dict.fromkeys(trial.day for trial in trials):
            record = one_day(subject, date, trials, labels, embeddings, direct, regularization)
            if record is not None:
                rows.append(record)
                print(subject, date, record['calibration_n'], record['test_n'],
                      {kind: {key: (v['correct'], round(v['balanced_accuracy'] * 100, 2))
                              for key, v in record['metrics'][kind].items()} for kind in METHODS}, flush=True)
    return rows


def summarize(rows, strategy):
    by_subject = {}
    changed = Counter()
    counts = Counter()
    for subject in sorted({record['subject'] for record in rows}):
        records = [row for row in rows if row['subject'] == subject
                   and all(strategy in row['metrics'][kind] for kind in METHODS)]
        if not records:
            continue
        truth = np.concatenate([row['labels'] for row in records])
        by_subject[subject] = {}
        comparison = {}
        for kind in METHODS:
            p = np.concatenate([row['metrics'][kind][strategy]['probabilities'] for row in records])
            by_subject[subject][kind] = measure(truth, p)
            comparison[kind] = p.argmax(axis=-1) == truth
        counts[subject] = len(truth)
        changed['semhaf_correct_only'] += int(np.sum(comparison['semhaf'] & ~comparison['fbcnet']))
        changed['fbcnet_correct_only'] += int(np.sum(comparison['fbcnet'] & ~comparison['semhaf']))
    stats = paired_statistics([r['semhaf']['balanced_accuracy'] for r in by_subject.values()],
                              [r['fbcnet']['balanced_accuracy'] for r in by_subject.values()])
    a, b = changed['semhaf_correct_only'], changed['fbcnet_correct_only']
    exact_trial_p = float(binomtest(a, a + b, .5).pvalue) if a + b else 1.
    return dict(test_counts=counts, subjects=by_subject, stats=stats,
                discordant_trials=changed, exact_trial_p=exact_trial_p)


def main():
    torch.set_num_threads(2)
    bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
    (ROOT / 'personal').mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        regularization, development_runs = choose_regularization(bundle)
        rows = run(bundle, regularization)
    summaries = {strategy: summarize(rows, strategy) for strategy in ('same_day', 'both')}
    output = dict(regularization=regularization, public_development_splits=development_runs, days=rows,
                  summaries=summaries)
    (ROOT / 'personal' / 'same_day_calibration.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    for strategy, results in summaries.items():
        print(strategy, regularization, results['test_counts'], results['stats'], flush=True)


if __name__ == '__main__':
    main()
