"""Calibrate a personal head on task activity relative to each pre-cue window."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from bci_maze.lk_mini.provenance import recording_source, recording_task
from bci_maze.lk_mini.quality import assess_signal_quality
from bci_maze.lk_mini.semhaf import CLASSES, filter_epochs, load_semhaf_bundle
from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES
from bci_maze.preprocessing import make_filter_bank

from experiment_paths import ROOT


SAMPLE_RATE = 250
PRE_CUE_SAMPLES = 500
CUE_MARGIN = 50
SENSOR_PAIRS = ((0, 1), (2, 4), (5, 7), (9, 11), (12, 13), (14, 15))


@dataclass
class Trial:
    day: str
    group: str
    index: int
    label: int
    task: np.ndarray
    rest: np.ndarray
    repaired_channels: tuple[str, ...] = ()


def channel_interpolator():
    from mne.channels import make_standard_montage

    montage = make_standard_montage('standard_1020').get_positions()['ch_pos']
    positions = np.array([montage[name] for name in DEFAULT_CHANNEL_NAMES])
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    motor_cortex = [DEFAULT_CHANNEL_NAMES.index(name) for name in ('C3', 'C4')]

    def repair(epoch, rest, bad):
        if len(bad) > 3 or set(bad).intersection(motor_cortex):
            return None
        good = np.setdiff1d(np.arange(len(positions)), bad)
        output = [epoch.copy(), rest.copy()]
        for channel in bad:
            nearest = good[np.argsort(distances[channel, good])[:4]]
            weights = distances[channel, nearest] ** -2
            weights /= weights.sum()
            for original, repaired in zip((epoch, rest), output):
                repaired[channel] = weights @ original[nearest]
        return tuple(output)

    return repair


def collect(subject, repair=None):
    trials = []
    for path in sorted(Path('data/recordings', subject).rglob('*.npz')):
        with np.load(path) as data:
            metadata = json.loads(data['metadata_json'].item())
            if (recording_task(metadata) != 'motor_imagery'
                    or recording_source(metadata) not in ('hardware', 'lsl')
                    or metadata.get('subject_id') != subject
                    or metadata['sample_rate'] != SAMPLE_RATE
                    or tuple(metadata['channel_names']) != DEFAULT_CHANNEL_NAMES):
                continue
            epochs = data['epochs']
            if not len(epochs):
                continue
            continuous = data['continuous']
            segment_ids = data['segment_ids']
            saved_rest = data['baseline_epochs'] if 'baseline_epochs' in data else None
            day = next(part for part in path.stem.split('-') if len(part) == 8 and part.isdigit())
            datetime.strptime(day, '%Y%m%d')
            for index, (stamp, epoch, label, artifact) in enumerate(zip(
                metadata['trials'], epochs, data['labels'], data['artifact'], strict=True
            )):
                if label != stamp['label'] or not np.array_equal(
                    epoch, continuous[:, stamp['start_sample']:stamp['stop_sample']]
                ):
                    raise ValueError(f'Trial samples or label disagree in {path.name}, row {index}')
                if artifact or label not in CLASSES or epoch.shape != (16, 1000):
                    continue
                if saved_rest is not None:
                    rest = saved_rest[index]
                else:
                    end = stamp['start_sample'] - CUE_MARGIN
                    start = end - PRE_CUE_SAMPLES
                    if start < 0 or not np.all(segment_ids[start:end] == stamp['segment_id']):
                        continue
                    if index and start < metadata['trials'][index - 1]['stop_sample']:
                        continue
                    rest = continuous[:, start:end]
                if rest.shape != (16, PRE_CUE_SAMPLES):
                    continue
                bad = sorted({channel for segment in (epoch, rest)
                              for channel, quality in enumerate(assess_signal_quality(segment, SAMPLE_RATE))
                              if quality.status == 'bad'})
                if bad:
                    fixed = repair(epoch, rest, bad) if repair else None
                    if fixed is None:
                        continue
                    epoch, rest = fixed
                trials.append(Trial(day, f"{path.name}:{stamp['block']}", index,
                                    CLASSES.index(label), epoch, rest,
                                    tuple(DEFAULT_CHANNEL_NAMES[channel] for channel in bad)))
    return sorted(trials, key=lambda trial: (trial.day, trial.group, trial.index))


def spectral_changes(task, rest):
    fields = []
    for band in ((7, 12), (12, 18), (18, 26), (26, 34)):
        sos = butter(4, band, fs=SAMPLE_RATE, btype='bandpass', output='sos')
        task_band = sosfiltfilt(sos, task, axis=-1)
        rest_band = sosfiltfilt(sos, rest, axis=-1)
        log_rest = np.log(np.var(rest_band, axis=-1).clip(1e-8))
        for task_window in (task_band[..., :500], task_band[..., 500:]):
            log_task = np.log(np.var(task_window, axis=-1).clip(1e-8))
            changes = log_task - log_rest
            fields.append(np.stack([changes[:, left] - changes[:, right]
                                    for left, right in SENSOR_PAIRS], axis=1))
    return np.concatenate(fields, axis=1)


def logvar_features(bundle, task, rest, *, attention_features=False, keep_token_axes=False):
    task_input = torch.from_numpy((filter_epochs(task) - bundle.mean) / bundle.std)
    rest_referenced = rest - rest.mean(axis=1, keepdims=True)
    rest_filtered = make_filter_bank(rest_referenced, sfreq=SAMPLE_RATE)
    rest_input = torch.from_numpy((rest_filtered - bundle.mean) / bundle.std)
    with torch.inference_mode():
        fbc, residual, scale = bundle.model.forward_branches(task_input)
        task_features = bundle.model.logvar_features(task_input)
        rest_features = bundle.model.logvar_features(rest_input).mean(dim=2, keepdim=True)
        relative = task_features - rest_features
        outputs = (fbc.softmax(-1).numpy(), (fbc + residual * scale).softmax(-1).numpy(),
                   task_features.flatten(1).numpy(), relative.flatten(1).numpy())
        if not attention_features:
            return outputs
        model = bundle.model
        tokens = model.embedding(model.band_se(relative)) + model.band_position + model.segment_position
        tokens = tokens.flatten(1, 2)
        previous_attention = None
        for block in model.encoder:
            tokens, previous_attention = block(tokens, previous_attention)
        represented = tokens.reshape(*relative.shape[:3], -1) if keep_token_axes else tokens.mean(1)
        return (*outputs, represented.numpy())


def score(labels, probability):
    return (float(balanced_accuracy_score(labels, probability.argmax(-1))),
            float(np.log(probability[np.arange(len(labels)), labels].clip(1e-10)).mean()))


def fit_head(features, labels, indices, strength):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=strength, class_weight='balanced', max_iter=800
    )).fit(features[indices], labels[indices])


def evaluate(bundle, trials, protocol, *, compare_attention=False, fixed_strength=None):
    labels = np.array([trial.label for trial in trials])
    days = np.array([trial.day for trial in trials])
    groups = np.array([trial.group for trial in trials])
    latest_day = days[-1]
    test = (days == latest_day) if protocol == 'cross_day' else (groups == groups[-1])
    fit_indices, test_indices = np.flatnonzero(~test), np.flatnonzero(test)
    if any(np.unique(labels[indices]).size != 2 for indices in (fit_indices, test_indices)):
        return None
    folds = []
    if len(np.unique(groups[fit_indices])) >= 2:
        folds = [(fit_indices[train], fit_indices[val]) for train, val in LeaveOneGroupOut().split(
            fit_indices, labels[fit_indices], groups[fit_indices]
        ) if np.unique(labels[fit_indices[train]]).size == 2
            and np.unique(labels[fit_indices[val]]).size == 2]
    if not folds and fixed_strength is None:
        return None

    task = np.stack([trial.task for trial in trials])
    rest = np.stack([trial.rest for trial in trials])
    extracted = logvar_features(bundle, task, rest, attention_features=compare_attention)
    public_fbc, public_se, plain, relative = extracted[:4]
    asymmetry = spectral_changes(task, rest)
    feature_sets = {'frozen': plain, 'rest_relative': relative,
                    'rest_asymmetry': asymmetry, 'rest_combined': np.column_stack((relative, asymmetry))}
    if compare_attention:
        feature_sets['rest_attention'] = extracted[4]
    if fixed_strength is None:
        validation_scores = {}
        for name, features in feature_sets.items():
            for strength in (.005, .05, .5):
                fold_scores = [score(labels[val], fit_head(features, labels, train, strength)
                                     .predict_proba(features[val])) for train, val in folds]
                validation_scores[name, strength] = tuple(np.mean(fold_scores, axis=0))
        target_features = ('rest_attention',) if compare_attention else ('frozen', 'rest_relative', 'rest_combined')
        selected_name, selected_strength = max((key for key in validation_scores if key[0] in target_features),
                                               key=validation_scores.get)

        def strength_for(name):
            return max((key for key in validation_scores if key[0] == name), key=validation_scores.get)[1]
    else:
        selected_name = 'rest_attention' if compare_attention else 'rest_relative'
        selected_strength = fixed_strength

        def strength_for(name):
            return fixed_strength

    selected = fit_head(feature_sets[selected_name], labels, fit_indices, selected_strength)
    personal_baseline = fit_head(asymmetry, labels, fit_indices, strength_for('rest_asymmetry'))
    predictions = {
        'public_fbc': public_fbc[test], 'public_se_mhaf': public_se[test],
        'personal_asymmetry': personal_baseline.predict_proba(asymmetry[test]),
        'personal_se_mhaf_features': selected.predict_proba(feature_sets[selected_name][test]),
    }
    if compare_attention:
        matched = fit_head(relative, labels, fit_indices, strength_for('rest_relative'))
        predictions['personal_fbc_logvar'] = matched.predict_proba(relative[test])
    scaler, classifier = selected.steps[0][1], selected.steps[1][1]
    model = dict(feature_set=selected_name, regularization=selected_strength,
                 mean=scaler.mean_.tolist(), std=scaler.scale_.tolist(),
                 weight=classifier.coef_.tolist(), bias=classifier.intercept_.tolist())
    return dict(fit_n=len(fit_indices), test_n=len(test_indices), validation_folds=len(folds),
                selection='fixed_strength' if fixed_strength is not None else 'group_cv',
                labels=labels[test].tolist(), test_groups=groups[test].tolist(), model=model,
                test_trials=[dict(group=trials[i].group, index=trials[i].index,
                                  repaired_channels=trials[i].repaired_channels) for i in test_indices],
                metrics={name: dict(balanced_accuracy=score(labels[test], values)[0],
                                    correct=int(np.sum(values.argmax(-1) == labels[test])),
                                    predictions=values.argmax(-1).tolist())
                         for name, values in predictions.items()})


def main(compare_attention, repair_channels, fixed_strength):
    torch.set_num_threads(2)
    bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
    results = []
    repair = channel_interpolator() if repair_channels else None
    with threadpool_limits(limits=2):
        for subject in ('S01', 'S02', 'S03', 'S04'):
            trials = collect(subject, repair=repair)
            for protocol in ('cross_day', 'last_block'):
                result = evaluate(bundle, trials, protocol, compare_attention=compare_attention,
                                  fixed_strength=fixed_strength) if trials else None
                results.append(dict(subject=subject, retained=len(trials), protocol=protocol, result=result,
                                    repaired_trials=sum(bool(trial.repaired_channels) for trial in trials)))
                if result:
                    print(subject, protocol, result['fit_n'], result['test_n'], result['model']['feature_set'],
                          {key: (entry['correct'], round(entry['balanced_accuracy'] * 100, 2))
                           for key, entry in result['metrics'].items()}, flush=True)
                else:
                    print(subject, protocol, 'no split', len(trials), flush=True)
    output = 'attention_calibration' if compare_attention else 'rest_calibration'
    if repair_channels:
        output += '_interpolated'
    if fixed_strength is not None:
        output += f'_C{fixed_strength:g}'
    (ROOT / 'personal' / f'{output}.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-attention', action='store_true')
    parser.add_argument('--repair-channels', action='store_true')
    parser.add_argument('--fixed-strength', type=float)
    args = parser.parse_args()
    main(args.compare_attention, args.repair_channels, args.fixed_strength)
