"""Audit task markers and compare legacy rest window definitions on matched trials."""

from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from bci_maze.lk_mini.quality import assess_signal_quality
from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES
from personal_rest import (CUE_MARGIN, PRE_CUE_SAMPLES, ROOT, SAMPLE_RATE,
                           channel_interpolator, collect, evaluate, load_semhaf_bundle)


def paired_trials(subject, repair):
    trials = collect(subject, repair=repair)
    by_file = defaultdict(list)
    for trial in trials:
        by_file[trial.group.split(':')[0]].append(trial)
    current, corrected, inventory = [], [], []
    for path in sorted(Path('data/recordings', subject).rglob('*.npz')):
        if path.name not in by_file:
            continue
        with np.load(path) as data:
            meta = json.loads(data['metadata_json'].item())
            timestamps, continuous, segments = data['timestamps'], data['continuous'], data['segment_ids']
            has_saved_quiet = 'baseline_epochs' in data
            cue_samples = round(meta['configuration']['cue_seconds'] * SAMPLE_RATE)
            offsets = []
            retained = 0
            for trial in by_file[path.name]:
                stamp = meta['trials'][trial.index]
                start, stop = stamp['start_sample'], stamp['stop_sample']
                offsets.append(dict(index=trial.index, segment=stamp['segment_id'],
                                    stamp_minus_marker_ms=round((timestamps[start] - stamp['cue_monotonic']) * 1000, 3),
                                    last_chunk_age_ms=round(stamp['cue_sample_age'] * 1000, 3)
                                    if stamp.get('cue_sample_age') is not None else None))
                if has_saved_quiet:
                    current.append(trial)
                    corrected.append(trial)
                    retained += 1
                    continue
                if meta['configuration']['prepare_seconds'] < PRE_CUE_SAMPLES / SAMPLE_RATE:
                    continue
                end = start - cue_samples
                begin = end - PRE_CUE_SAMPLES
                if begin < 0 or not np.all(segments[begin:stop] == stamp['segment_id']):
                    continue
                if trial.index and begin < meta['trials'][trial.index - 1]['stop_sample']:
                    continue
                raw_task = continuous[:, start:stop]
                before = continuous[:, start - CUE_MARGIN - PRE_CUE_SAMPLES:start - CUE_MARGIN]
                after = continuous[:, begin:end]
                bad = {DEFAULT_CHANNEL_NAMES.index(name) for name in trial.repaired_channels}
                bad |= {index for index, state in enumerate(assess_signal_quality(after, SAMPLE_RATE))
                        if state.status == 'bad'}
                bad = sorted(bad)
                previous = repair(raw_task, before, bad) if bad else (raw_task, before)
                updated = repair(raw_task, after, bad) if bad else (raw_task, after)
                if previous is None or updated is None:
                    continue
                np.testing.assert_array_equal(previous[0], updated[0])
                channels = tuple(DEFAULT_CHANNEL_NAMES[index] for index in bad)
                current.append(replace(trial, task=previous[0], rest=previous[1], repaired_channels=channels))
                corrected.append(replace(trial, task=updated[0], rest=updated[1], repaired_channels=channels))
                retained += 1
            overlapping_samples = min(PRE_CUE_SAMPLES, max(0, cue_samples - CUE_MARGIN))
            inventory.append(dict(file=path.name, saved_baseline=has_saved_quiet, used=retained,
                                  original_prepare_overlap_with_direction_ms=0 if has_saved_quiet else
                                  overlapping_samples * 1000 / SAMPLE_RATE, offsets=offsets))
    order = lambda t: (t.day, t.group, t.index)
    return sorted(current, key=order), sorted(corrected, key=order), inventory


def main():
    torch.set_num_threads(2)
    repair = channel_interpolator()
    bundle = load_semhaf_bundle(ROOT.parent / 'pretrained/lk_semhaf16.pt', device='cpu')
    records = []
    with threadpool_limits(limits=2):
        for subject in ('S01', 'S02', 'S03', 'S04'):
            old, new, inventory = paired_trials(subject, repair)
            row = dict(subject=subject, recordings=inventory)
            for name, trials in [('before_task', old), ('before_direction', new)]:
                result = evaluate(bundle, trials, 'cross_day', compare_attention=True,
                                  fixed_strength=.05) if trials else None
                row[name] = result
                if result:
                    print(subject, name, result['fit_n'], result['test_n'],
                          {key: round(result['metrics'][key]['balanced_accuracy']*100, 2)
                           for key in ('public_fbc', 'personal_fbc_logvar', 'personal_se_mhaf_features')}, flush=True)
            if row['before_task'] is not None:
                for key in ('fit_n', 'test_n', 'labels', 'test_trials'):
                    assert row['before_task'][key] == row['before_direction'][key]
            # Refit on the other dates to measure the effect of the skewed recording.
            suspect_files = {entry['file'] for entry in inventory if entry['offsets']
                             and all(abs(trial['stamp_minus_marker_ms']) > 250 for trial in entry['offsets'])}
            if suspect_files and new:
                latest = new[-1].day
                fit_subset = [trial for trial in new if trial.day == latest
                              or trial.group.split(':')[0] not in suspect_files]
                row['sensitivity'] = dict(excluded_from_fit=sorted(suspect_files),
                                          result=evaluate(bundle, fit_subset, 'cross_day',
                                                          compare_attention=True, fixed_strength=.05))
                sensitivity = row['sensitivity']['result']
                if sensitivity:
                    assert sensitivity['test_trials'] == row['before_direction']['test_trials']
                    print(subject, 'without skewed recording', sensitivity['fit_n'], sensitivity['test_n'],
                          {key: round(item['balanced_accuracy'] * 100, 2) for key, item in
                           sensitivity['metrics'].items()}, flush=True)
            records.append(row)
    (ROOT / 'personal' / 'timing_audit.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
