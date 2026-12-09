"""Compare task-relative calibration heads on the raw BCIC 2a GDF sessions."""

import argparse
import json
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from bci_maze.models import build_model
from bci_maze.preprocessing import make_filter_bank
from bci_maze.training import apply_norm_stats

from experiment_paths import ROOT
from evaluate_pooled import paired_statistics


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_session(tag, session):
    stem = tag + session
    raw = mne.io.read_raw_gdf(Path('data/BCIC2a', stem + '.gdf'), preload=True, verbose='ERROR')
    eeg = raw.get_data(picks=np.arange(22)) * 1e6
    onsets = [round(event['onset'] * 250) for event in raw.annotations
              if event['description'] == '768']
    with np.load(Path('data/processed/bcic2a', stem + '.npz')) as data:
        keep = ~data['artifact']
        labels = data['y'][keep]
        task = data['raw_x'][keep]
    selected_onsets = np.array(onsets)[keep]
    task_from_gdf = np.stack([eeg[:, onset + 500:onset + 1500] for onset in selected_onsets])
    np.testing.assert_array_equal(np.nan_to_num(task_from_gdf.astype(np.float32)), task)
    rest = np.stack([eeg[:, onset:onset + 500] for onset in selected_onsets]).astype(np.float32)
    run_starts = [round(event['onset'] * 250) for event in raw.annotations if event['description'] == '32766']
    runs = np.searchsorted(run_starts, np.asarray(onsets), side='right') - 1
    runs = np.searchsorted(np.unique(runs), runs)[keep]
    return make_filter_bank(task), make_filter_bank(np.nan_to_num(rest)), labels, runs


def load_model(tag, kind):
    suffix = '' if kind == 'semhaf' else '_fbcnet'
    checkpoint = ROOT / 'bcic2a' / f'{tag}_tuned{suffix}.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    model = build_model(state['model_name']).to(DEVICE).eval()
    model.load_state_dict(state['model'])
    return model, state['norm_stats'], checkpoint.name


def logvar(spatial, values):
    filtered = spatial(values)
    var = filtered.reshape(len(filtered), 9, 32, -1, 250).var(dim=-1)
    return var.clamp(1e-6, 1e6).log().permute(0, 1, 3, 2).contiguous()


@torch.inference_mode()
def features(model, normalization, task, rest):
    task_tensor = torch.from_numpy(apply_norm_stats(task, normalization))
    rest_tensor = torch.from_numpy(apply_norm_stats(rest, normalization))
    is_semhaf = hasattr(model, 'fbc_branch')
    branch = model.fbc_branch if is_semhaf else model
    probabilities, relative_features, window_features, task_features = [], [], [], []
    for task_batch, rest_batch in zip(task_tensor.split(32), rest_tensor.split(32)):
        task_batch, rest_batch = task_batch.to(DEVICE), rest_batch.to(DEVICE)
        probabilities.append(model(task_batch).softmax(-1).cpu().numpy())
        signal = logvar(branch.spatial, task_batch)
        task_features.append(signal.mean(2).flatten(1).cpu().numpy())
        relative = signal - logvar(branch.spatial, rest_batch).mean(2, keepdim=True)
        relative_features.append(relative.mean(2).flatten(1).cpu().numpy())
        if is_semhaf:
            tokens = model.embedding(model.band_se(relative)) + model.band_position + model.segment_position
            tokens = tokens.flatten(1, 2)
            previous_attention = None
            for block in model.encoder:
                tokens, previous_attention = block(tokens, previous_attention)
            window_features.append(tokens.mean(1).cpu().numpy())
        else:
            window_features.append(relative.flatten(1).cpu().numpy())
    return (np.concatenate(probabilities), {'mean': np.concatenate(relative_features),
                                           'windows': np.concatenate(window_features),
                                           'task': np.concatenate(task_features)})


def score(labels, probabilities):
    return (float(np.mean(probabilities.argmax(-1) == labels)),
            float(np.log(probabilities[np.arange(len(labels)), labels].clip(1e-8)).mean()))


def fit_classifier(features, labels, strength):
    return make_pipeline(StandardScaler(), LogisticRegression(C=strength, class_weight='balanced',
                                                               max_iter=800)).fit(features, labels)


def evaluate(subject):
    tag = f'A{subject:02d}'
    task, rest, labels, _ = load_session(tag, 'T')
    fit, val = train_test_split(np.arange(len(labels)), test_size=.2, random_state=42 + subject,
                                stratify=labels)
    models = {kind: load_model(tag, kind) for kind in ('semhaf', 'fbcnet')}
    heads = {}
    for kind, (model, normalization, checkpoint) in models.items():
        original, training = features(model, normalization, task, rest)
        trials = {}
        for names in ('mean', 'windows'):
            values = training[names]
            for strength in (.003, .03, .3):
                classifier = fit_classifier(values[fit], labels[fit], strength)
                prediction = classifier.predict_proba(values[val])
                for weight in (0., .2, .4, .6, .8, 1.):
                    trials[names, strength, weight] = score(labels[val], (1 - weight) * original[val]
                                                              + weight * prediction)
        name, strength, weight = max(trials, key=trials.get)
        heads[kind] = (name, weight, fit_classifier(training[name], labels, strength), checkpoint)

    test, test_rest, truth, _ = load_session(tag, 'E')
    result = {}
    for kind, (model, normalization, _) in models.items():
        original, test_features = features(model, normalization, test, test_rest)
        name, weight, head, checkpoint = heads[kind]
        probability = (1 - weight) * original + weight * head.predict_proba(test_features[name])
        result[kind] = dict(accuracy=score(truth, probability)[0], original_accuracy=score(truth, original)[0],
                            feature=name, weight=weight, predictions=probability.argmax(-1).tolist())
        joblib.dump(dict(head=head, feature=name, weight=weight, checkpoint=checkpoint),
                    ROOT / 'bcic2a' / f'{tag}_relative_{kind}.joblib', compress=3)
    return dict(subject=tag, labels=truth.tolist(), **result)


def fused_head(values, labels, original, fit, predict_on, strength, weights):
    classifier = fit_classifier(values[fit], labels[fit], strength)
    head = classifier.predict_proba(values[predict_on])
    return [(1 - weight) * original[predict_on] + weight * head for weight in weights]


def evaluate_calibration(subject):
    tag = f'A{subject:02d}'
    train, train_rest, y_t, run_t = load_session(tag, 'T')
    test, test_rest, y_e, run_e = load_session(tag, 'E')
    # Simulate target-day calibration in T. E's first two runs are always calibration.
    fits = (run_t < 2, (run_t >= 2) & (run_t < 4))
    validations = ((run_t >= 2) & (run_t < 4), run_t >= 4)
    calibration, heldout = run_e < 2, run_e >= 2
    weights = (0., .25, .5, .75, 1.)
    result = {}
    for kind in ('semhaf', 'fbcnet'):
        model, norm, checkpoint = load_model(tag, kind)
        p_t, f_t = features(model, norm, train, train_rest)
        p_e, f_e = features(model, norm, test, test_rest)
        candidates = {}
        for name, features_t in f_t.items():
            for strength in (.003, .03, .3, 3.):
                validation_probabilities = [fused_head(features_t, y_t, p_t, f, v, strength, weights)
                                            for f, v in zip(fits, validations)]
                for index, weight in enumerate(weights):
                    fold_scores = [score(y_t[val], prediction[index]) for val, prediction
                                   in zip(validations, validation_probabilities)]
                    candidates[name, strength, weight] = tuple(np.mean(fold_scores, axis=0))
        name, strength, weight = max(candidates, key=candidates.get)
        head = fit_classifier(f_e[name][calibration], y_e[calibration], strength)
        original = p_e[heldout]
        probabilities = (1 - weight) * original + weight * head.predict_proba(f_e[name][heldout])
        result[kind] = dict(accuracy=score(y_e[heldout], probabilities)[0],
                            original_accuracy=score(y_e[heldout], original)[0], feature=name,
                            weight=weight, strength=strength, predictions=probabilities.argmax(-1).tolist())
        joblib.dump(dict(head=head, feature=name, weight=weight, checkpoint=checkpoint),
                    ROOT / 'bcic2a' / f'{tag}_target_day_{kind}.joblib', compress=3)
    return dict(subject=tag, calibration_n=int(calibration.sum()), labels=y_e[heldout].tolist(), **result)


def main(calibrate_target_day):
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        rows = []
        for subject in range(1, 10):
            row = (evaluate_calibration if calibrate_target_day else evaluate)(subject)
            rows.append(row)
            print(row['subject'], {kind: (round(row[kind]['accuracy'] * 100, 2), row[kind]['weight'])
                                   for kind in ('semhaf', 'fbcnet')}, flush=True)
    comparisons = paired_statistics([row['semhaf']['accuracy'] for row in rows],
                                     [row['fbcnet']['accuracy'] for row in rows])
    output = 'bcic2a_target_day.json' if calibrate_target_day else 'bcic2a_relative.json'
    summary = dict(subjects=rows, comparison=comparisons)
    if calibrate_target_day:
        summary['comparison_original_fbc'] = paired_statistics(
            [row['semhaf']['accuracy'] for row in rows], [row['fbcnet']['original_accuracy'] for row in rows])
    (ROOT / output).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate-target-day', action='store_true')
    main(parser.parse_args().calibrate_target_day)
