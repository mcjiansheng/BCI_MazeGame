import json
import sys
from types import SimpleNamespace

import numpy as np

from scripts import collect_lk_mi


def test_collection_saves_completed_trial_and_records_interrupted_trial(monkeypatch, tmp_path):
    source = SimpleNamespace(sample_rate=10, channel_names=("C3", "C4"), recovery_stats={"reconnects": 1}, recovery_events=[])

    class Recorder:
        error = None
        recovering = False
        fresh = True
        last_sample_age = 0.0
        segment_id = 0
        sample_count = 0

        def __init__(self, source):
            self.source = source

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return self.sample_count, self.segment_id

        def recent(self, count):
            return np.ones((2, count))

        def wait_for_samples(self, stop, timeout, *, segment_id=None):
            return segment_id == self.segment_id

        def segment(self, start, stop, *, segment_id=None):
            assert segment_id == self.segment_id == 0
            return np.ones((2, stop - start))

        def snapshot(self):
            return np.ones((2, 20)), np.r_[np.arange(10) / 10, 3 + np.arange(10) / 10]

        def snapshot_received_timestamps(self):
            return np.full(self.snapshot()[1].shape, np.nan)

        def snapshot_segment_ids(self):
            return np.repeat([0, 1], 10)

    recorder = Recorder(source)

    class Display:
        aborted = False

        def __init__(self, fullscreen):
            pass

        def begin_trial(self):
            pass

        def set_plan(self, text):
            self.plan = text

        def consume_artifact(self):
            return False

        def close(self):
            pass

        def show(self, phase, *args):
            if phase == "开始运动想象":
                if recorder.sample_count:
                    recorder.segment_id = 1
                recorder.sample_count += 10
            return True

    output = tmp_path / "partial.npz"
    monkeypatch.setattr(collect_lk_mi, "source_from_args", lambda args: source)
    monkeypatch.setattr(collect_lk_mi, "ContinuousRecorder", lambda source: recorder)
    monkeypatch.setattr(collect_lk_mi, "CueDisplay", Display)
    monkeypatch.setattr(sys, "argv", ["collect", "--subject", "test", "--backend", "synthetic", "--blocks", "1", "--trials-per-class", "1", "--imagery-seconds", "1", "--output", str(output)])
    assert collect_lk_mi.main() == 3
    with np.load(output, allow_pickle=False) as saved:
        assert saved["epochs"].shape == (1, 2, 10)
        assert len(saved["labels"]) == len(saved["artifact"]) == len(saved["blocks"]) == 1
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["trials"][0]["trial_index"] == 0
        assert metadata["discarded_trials"][0]["trial_index"] == 1
        assert metadata["discarded_trials"][0]["reason"] == "stream_interrupted"


def test_stale_stream_at_imagery_start_discards_the_trial_without_showing_imagery(monkeypatch, tmp_path):
    source = SimpleNamespace(sample_rate=10, channel_names=("C3", "C4"), recovery_stats={}, recovery_events=[])

    class Recorder:
        error = None
        recovering = False
        fresh = True
        last_sample_age = 0.0
        segment_id = 0
        sample_count = 0

        def __init__(self, source):
            self.source = source

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return self.sample_count, self.segment_id

        def recent(self, count):
            return np.ones((2, count))

        def wait_for_samples(self, stop, timeout, *, segment_id=None):
            return True

        def segment(self, start, stop, *, segment_id=None):
            return np.ones((2, stop - start))

        def snapshot(self):
            return np.ones((2, 20)), np.arange(20) / 10

        def snapshot_received_timestamps(self):
            return np.full(20, np.nan)

        def snapshot_segment_ids(self):
            return np.zeros(20, dtype=np.int64)

    recorder = Recorder(source)
    phases = []

    class Display:
        aborted = False

        def __init__(self, fullscreen):
            self.trial = 0

        def begin_trial(self):
            self.trial += 1

        def set_plan(self, text):
            pass

        def consume_artifact(self):
            return False

        def close(self):
            pass

        def show(self, phase, *args):
            phases.append((self.trial, phase))
            if phase == "任务提示" and self.trial == 1:
                recorder.fresh, recorder.last_sample_age = False, 1.2  # the link stalls during the cue
            elif phase == "等待数据":
                recorder.fresh, recorder.last_sample_age = True, 0.0
            elif phase == "开始运动想象":
                recorder.sample_count += 10
            return True

    output = tmp_path / "stale.npz"
    monkeypatch.setattr(collect_lk_mi, "source_from_args", lambda args: source)
    monkeypatch.setattr(collect_lk_mi, "ContinuousRecorder", lambda source: recorder)
    monkeypatch.setattr(collect_lk_mi, "CueDisplay", Display)
    monkeypatch.setattr(sys, "argv", ["collect", "--subject", "test", "--backend", "synthetic", "--blocks", "1", "--trials-per-class", "1", "--imagery-seconds", "1", "--output", str(output)])
    assert collect_lk_mi.main() == 3
    assert (1, "开始运动想象") not in phases and (2, "等待数据") in phases and (2, "开始运动想象") in phases
    with np.load(output, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata_json"]))
    assert metadata["discarded_trials"] == [dict(
        trial_index=0, block=0, label=metadata["discarded_trials"][0]["label"], start_sample=0, segment_id=0,
        cue_monotonic=metadata["discarded_trials"][0]["cue_monotonic"], cue_sample_age=1.2,
        reason="stale_stream_before_imagery")]
    assert metadata["trials"][0]["trial_index"] == 1 and metadata["trials"][0]["cue_sample_age"] == 0.0
    assert metadata["configuration"]["freshness_limit_seconds"] == 0.5
