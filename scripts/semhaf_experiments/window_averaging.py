"""Evaluate inference with small shifts of the boundaries within each EEG trial."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats
from evaluate_pooled import paired_statistics
from first_block_reflection import representations, symmetric_classifier
from multitime_public import covariances, score as public_score
from neural_session_tuning import centered_prior, model_from, pooled_inputs, predict
from pairwise_personal import load_public
from personal_rest import channel_interpolator, fit_head, load_semhaf_bundle, score
from personal_timing import paired_trials
from public_ensemble import KINDS, ROOT, blend, fit_covariance, prepare, read
from same_day_calibration import chronological, full_classes, measure, summarize
from session_centering import kernels


OFFSETS = (25, 75)
WEIGHTS = (.25, .5, 1.)
PUBLIC_OUTPUT = ROOT / 'bcic2a_window_averaging.json'
LOCAL_OUTPUT = ROOT / 'personal' / 'window_averaging.json'


def move_window(values, offset):
    pad = abs(offset)
    edges = [(0, 0)] * (values.ndim - 1) + [(pad, pad)]
    start = pad + offset
    return np.pad(values, edges, mode='reflect')[..., start:start + values.shape[-1]].copy()


def mix(standard, shifted, weight):
    return (1 - weight) * standard + weight * shifted


def choose(rates):
    best = max((item for item in rates if item[1] > 0), key=rates.__getitem__)
    width, weight = best
    return dict(width=width, weight=weight, enable=bool(rates[best] > rates[0, 0.]),
                validation_original=float(rates[0, 0.][0]), validation_averaged=float(rates[best][0]))


def aligned_predictions(raw, checkpoints, covariance, options, gram, labels, weights, widths):
    individual, pooled = checkpoints
    pooled = {'model_name': 'se_mhaf_conformer_final_logvar', **pooled}
    normal = apply_norm_stats(make_filter_bank(raw), individual['norm_stats'])
    aligned = pooled_inputs(raw, pooled).numpy()
    networks = (model_from(individual, raw.shape[-2]), model_from(pooled, raw.shape[-2]))

    def prior(offset):
        inputs = (normal, aligned)
        if offset:
            inputs = tuple(move_window(values, offset) for values in inputs)
        parts = [predict(model, torch.from_numpy(data)) for model, data in zip(networks, inputs, strict=True)]
        return blend(np.stack((*parts, covariance)), weights)

    standard = prior(0)
    result = {0: centered_prior(standard, gram, labels, options)}
    for width in widths:
        average = (standard + prior(-width) + prior(width)) / 3
        result[width] = centered_prior(average, gram, labels, options)
    return result


def public_run(previous):
    ensemble = json.loads((ROOT / 'bcic2a_validation_ensemble.json').read_bytes())['subjects']
    centered = json.loads((ROOT / 'bcic2a_session_centering.json').read_bytes())
    rows = []
    for index, original, reference in zip(range(1, 10), ensemble, centered['subjects'], strict=True):
        subject = prepare('bcic2a', index, 4)
        tag, train, labels, val = (subject[k] for k in ('tag', 'cov', 'labels', 'val'))
        assert tag == original['subject'] == reference['subject']
        fit = np.setdiff1d(np.arange(len(labels)), val)
        if previous is None:
            t_raw, t_labels = read('bcic2a', tag, 'T')
            np.testing.assert_array_equal(labels, t_labels)
            dev, _ = fit_covariance(train[:, fit], labels[fit], train[:, val])
            dev_grams = kernels(train[:, fit], train[:, val])
        raw, truth = read('bcic2a', tag, 'E')
        np.testing.assert_array_equal(truth, reference['labels'])
        target = covariances(raw)
        cov, _ = fit_covariance(train, labels, target)
        grams = kernels(train, target)
        row = dict(subject=tag, labels=truth.tolist())
        for kind in KINDS:
            old = centered['settings'][tag][kind]['centered']
            amount, options = old['amount'], old['option']
            weights = np.array(original[kind]['weights'])
            state = subject['checkpoints'][kind]
            if previous is None:
                val_p = aligned_predictions(t_raw[val], state, dev, options, dev_grams[amount], labels[fit], weights, OFFSETS)
                rates = {(width, w): public_score(labels[val], mix(val_p[0], val_p[width], w))
                         for width in OFFSETS for w in WEIGHTS}
                rates[0, 0.] = public_score(labels[val], val_p[0])
                setting = choose(rates)
            else:
                setting = previous['subjects'][index - 1][kind]['setting']
            width, weight = setting['width'], setting['weight']
            p = aligned_predictions(raw, state, cov, options, grams[amount], labels, weights, (width,))
            np.testing.assert_array_equal(p[0].argmax(1), reference[kind]['centered']['predictions'])
            averaged = mix(p[0], p[width], weight)
            variants = dict(original=p[0], averaged=averaged, selected=averaged if setting['enable'] else p[0])
            row[kind] = dict(setting=setting, modes={name: dict(accuracy=public_score(truth, values)[0],
                                                               predictions=values.argmax(1).tolist())
                                                    for name, values in variants.items()})
        rows.append(row)
        print(tag, {kind: {name: round(v['accuracy'] * 100, 2) for name, v in row[kind]['modes'].items()}
                    for kind in KINDS}, flush=True)
    comparison = {mode: paired_statistics(*[[row[kind]['modes'][mode]['accuracy'] for row in rows] for kind in KINDS])
                  for mode in rows[0]['semhaf']['modes']}
    return dict(subjects=rows, comparison=comparison)


def local_vectors(bundle, task, rest, widths):
    return {offset: representations(bundle, move_window(task, offset) if offset else task, rest)
            for offset in sorted({0, *widths, *(-width for width in widths)})}


def reflected_prediction(original, mirror, vectors, kind, test, weight):
    standard, reflected = vectors
    return mix(original.predict_proba(standard[kind][test]), mirror.predict_proba(reflected[kind][test]), weight)


def local_development(bundle, base, reflected):
    rates = {kind: {(0, 0.): [], **{(width, weight): [] for width in OFFSETS for weight in WEIGHTS}}
             for kind in KINDS}
    splits = 0
    for tag in ('A08', 'A09'):
        task, rest, labels = load_public(tag)
        with np.load(Path('data/processed/bcic2a', f'{tag}T.npz')) as r:
            usable = ~r['artifact'] & np.isin(r['y'], (0, 1))
            np.testing.assert_array_equal(labels, r['y'][usable])
        runs = np.flatnonzero(usable) // 48
        x = local_vectors(bundle, task, rest, OFFSETS)
        for run in np.unique(runs)[:-1]:
            test = runs > run
            for shots in (1, 3, 5):
                fit = np.concatenate([np.flatnonzero((runs == run) & (labels == c))[:shots] for c in (0, 1)])
                if not all(full_classes(labels, part) for part in (fit, test)):
                    continue
                splits += 1
                for kind in KINDS:
                    choice = reflected['settings'][kind]['reflection']
                    original = fit_head(x[0][0][kind], labels, fit, base['regularization'][kind])
                    mirror = symmetric_classifier(x[0][1][kind], labels, fit, choice['penalty'])
                    p = {offset: reflected_prediction(original, mirror, data, kind, test, choice['weight'])
                         for offset, data in x.items()}
                    rates[kind][0, 0.].append(score(labels[test], p[0]))
                    for width in OFFSETS:
                        average = (p[0] + p[-width] + p[width]) / 3
                        for weight in WEIGHTS:
                            rates[kind][width, weight].append(score(labels[test], mix(p[0], average, weight)))
    settings = {kind: choose({key: tuple(np.mean(entries, axis=0)) for key, entries in options.items()})
                for kind, options in rates.items()}
    return settings, splits


def local_run(previous):
    base = json.loads((LOCAL_OUTPUT.parent / 'same_day_calibration.json').read_bytes())
    reflected = json.loads((LOCAL_OUTPUT.parent / 'first_block_reflection.json').read_bytes())
    fixed = {(r['subject'], r['day']): r for r in reflected['days']}
    bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
    if previous is None:
        settings, splits = local_development(bundle, base, reflected)
    else:
        settings, splits = previous['settings'], previous['development_splits']
    widths = {setting['width'] for setting in settings.values()}
    rows = []
    repair = channel_interpolator()
    for subject in sorted({r['subject'] for r in base['days']}):
        _, trials, _ = paired_trials(subject, repair)
        trials = sorted(trials, key=chronological)
        task, rest = (np.stack([getattr(t, key) for t in trials]) for key in ('task', 'rest'))
        x = local_vectors(bundle, task, rest, widths)
        groups = np.array([t.group for t in trials])
        labels = np.array([t.label for t in trials])
        for expected in base['days']:
            if expected['subject'] != subject:
                continue
            date = expected['day']
            reference = fixed[subject, date]
            test = np.isin(groups, expected['test_groups'])
            truth = labels[test]
            ids = [dict(group=t.group, index=t.index) for t, keep in zip(trials, test, strict=True) if keep]
            assert ids == expected['test_trial_ids'] == reference['test_trial_ids']
            np.testing.assert_array_equal(truth, expected['labels'])
            metrics = {}
            for kind in KINDS:
                old = reflected['settings'][kind]['reflection']
                original = joblib.load(LOCAL_OUTPUT.parent / f'{subject}_{date}_{kind}_same_day_calibration.joblib')
                mirror = joblib.load(LOCAL_OUTPUT.parent / f'{subject}_{date}_{kind}_reflection_reflection.joblib')
                width = settings[kind]['width']
                p = {offset: reflected_prediction(original, mirror, x[offset], kind, test, old['weight'])
                     for offset in (0, -width, width)}
                np.testing.assert_allclose(p[0], reference['metrics'][kind]['reflection']['probabilities'], atol=1e-8)
                averaged = mix(p[0], (p[0] + p[-width] + p[width]) / 3, settings[kind]['weight'])
                modes = dict(original=p[0], averaged=averaged, selected=averaged if settings[kind]['enable'] else p[0])
                metrics[kind] = {key: measure(truth, values) for key, values in modes.items()}
            rows.append(dict(subject=subject, day=date, labels=truth.tolist(), test_trial_ids=ids, metrics=metrics))
            print(subject, date, {kind: {mode: round(v['balanced_accuracy'] * 100, 2) for mode, v in stats.items()}
                                  for kind, stats in metrics.items()}, flush=True)
    return dict(settings=settings, development_splits=splits, days=rows,
                comparison={mode: summarize(rows, mode) for mode in ('original', 'selected', 'averaged')})


def main(dataset, verify):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    output, run = (PUBLIC_OUTPUT, public_run) if dataset == 'bcic2a' else (LOCAL_OUTPUT, local_run)
    previous = json.loads(output.read_bytes()) if verify else None
    with threadpool_limits(limits=2):
        report = run(previous)
    if verify:
        assert report == previous
        print(dataset, 'predictions reproduced.')
    else:
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print({key: v.get('stats', v) for key, v in report['comparison'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('bcic2a', 'personal'))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    main(args.dataset, args.verify)
