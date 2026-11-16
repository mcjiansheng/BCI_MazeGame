import time

import numpy as np
import pytest

from bci_maze.lk_mini.recording import (
    ContinuousRecorder,
    TrialRecord,
    load_mi_recordings,
    save_mi_recording,
)
from bci_maze.lk_mini.source import EEGChunk, EEGSource


class FiniteSource(EEGSource):
    sample_rate = 10
    channel_names = ("C3", "C4")

    def __init__(self):
        self.position = 0
        self.running = False

    def start(self):
        self.position = 0
        self.running = True

    def read(self, timeout=0.25):
        if not self.running:
            raise RuntimeError("not started")
        if self.position >= 12:
            time.sleep(0.001)
            return EEGChunk(np.empty((2, 0)), np.empty(0))
        stop = min(self.position + 4, 12)
        samples = np.arange(self.position, stop, dtype=float)
        self.position = stop
        return EEGChunk(np.vstack((samples, samples + 100)), samples / self.sample_rate)

    def stop(self):
        self.running = False


def test_recorder_segments_across_chunks():
    with ContinuousRecorder(FiniteSource()) as recorder:
        assert recorder.wait_for_samples(12, timeout=1.0)
        assert np.array_equal(recorder.recent(5)[0], np.arange(7, 12))
        assert np.array_equal(recorder.segment(3, 10)[0], np.arange(3, 10))
        continuous, timestamps = recorder.snapshot()
    assert continuous.shape == (2, 12)
    assert timestamps.shape == (12,)


def test_recording_round_trip_and_block_offsets(tmp_path):
    paths = []
    for session in range(2):
        path = tmp_path / f"session-{session}.npz"
        trials = [
            TrialRecord(0, 0, "left_hand", 0, 10, 1.0),
            TrialRecord(1, 1, "right_hand", 10, 20, 2.0),
        ]
        save_mi_recording(
            path,
            continuous=np.zeros((2, 20)),
            timestamps=np.arange(20) / 10,
            epochs=np.zeros((2, 2, 10)),
            labels=("left_hand", "right_hand"),
            trials=trials,
            sample_rate=10,
            channel_names=("C3", "C4"),
            subject_id="S01",
            session_id=str(session),
            configuration={"backend": "synthetic"},
        )
        paths.append(path)

    loaded = load_mi_recordings(paths)
    assert loaded["epochs"].shape == (4, 2, 10)
    assert loaded["blocks"].tolist() == [0, 1, 2, 3]
    assert len(loaded["metadata"]) == 2


def test_recorder_stops_at_gap_and_keeps_previous_samples():
    class GappedSource(FiniteSource):
        def read(self, timeout=0.25):
            chunk = super().read(timeout)
            if self.position > 4:
                return EEGChunk(chunk.data, chunk.monotonic_timestamps + 1.0)
            return chunk

    with ContinuousRecorder(GappedSource()) as recorder:
        with pytest.raises(RuntimeError, match="stopped unexpectedly"):
            recorder.wait_for_samples(12, timeout=1)
        data, timestamps = recorder.snapshot()
    assert data.shape == (2, 4)
    assert np.allclose(timestamps, np.arange(4) / 10)


def test_recorder_keeps_recovered_segments_separate_and_rejects_cross_gap_trial():
    class RecoveringSource(FiniteSource):
        def read(self, timeout=0.25):
            chunk = super().read(timeout)
            segment = int(self.position > 4)
            return EEGChunk(chunk.data, chunk.monotonic_timestamps + segment, segment_id=segment)

    with ContinuousRecorder(RecoveringSource()) as recorder:
        assert recorder.wait_for_samples(12, timeout=1)
        assert recorder.snapshot_segment_ids().tolist() == [0] * 4 + [1] * 8
        assert recorder.recent(12).shape[1] == 8
        # The completed old segment survives a later reconnect.
        assert recorder.wait_for_samples(4, timeout=0, segment_id=0)
        assert recorder.last_sample_age is not None and recorder.last_sample_age < 1
        assert not recorder.wait_for_samples(8, timeout=0.1, segment_id=0)
        with pytest.raises(ValueError, match="segment boundary"):
            recorder.segment(2, 8)
        with pytest.raises(ValueError, match="segment boundary"):
            recorder.segment(4, 8, segment_id=0)
        assert recorder.segment(4, 8, segment_id=1).shape == (2, 4)
        data, timestamps = recorder.snapshot()
    assert data.shape == (2, 12)
    assert timestamps[4] - timestamps[3] > 1


def test_completed_endpoint_survives_later_recovery_but_missing_tail_does_not():
    class RecoveringSource(FiniteSource):
        recovering = True

    recorder = ContinuousRecorder(RecoveringSource())
    assert recorder.last_sample_age is None
    recorder._chunks = [np.ones((2, 8))]
    recorder._segment_ids = [0]
    recorder._samples = 8
    recorder.error = RuntimeError("later source failure")
    assert recorder.wait_for_samples(8, timeout=0, segment_id=0)
    with pytest.raises(RuntimeError, match="stopped unexpectedly"):
        recorder.wait_for_samples(9, timeout=0, segment_id=0)
    recorder.error = None
    assert not recorder.wait_for_samples(9, timeout=0, segment_id=0)


def test_recording_persists_discarded_trials_and_recovery_metadata(tmp_path):
    import json

    path = save_mi_recording(
        tmp_path / "segmented.npz", continuous=np.ones((2, 20)),
        timestamps=np.arange(20) / 10, epochs=np.ones((1, 2, 10)),
        labels=["left_hand"], trials=[TrialRecord(0, 0, "left_hand", 0, 10, 0)],
        sample_rate=10, channel_names=("C3", "C4"), subject_id="test", session_id="recovery",
        configuration={}, segment_ids=np.repeat([0, 1], 10),
        discarded_trials=[{"trial_index": 1, "reason": "stream_interrupted"}],
        recovery_stats={"reconnects": 1}, recovery_events=[{"type": "reconnected"}],
    )
    with np.load(path, allow_pickle=False) as saved:
        assert saved["segment_ids"].tolist() == [0] * 10 + [1] * 10
        metadata = json.loads(str(saved["metadata_json"]))
        assert metadata["discarded_trials"][0]["reason"] == "stream_interrupted"
        assert metadata["recovery_stats"]["reconnects"] == 1
    assert load_mi_recordings([path])["epochs"].shape == (1, 2, 10)


def test_recorder_preserves_raw_received_timestamps(tmp_path):
    class ReceivedSource(FiniteSource):
        def read(self, timeout=0.25):
            chunk = super().read(timeout)
            return EEGChunk(chunk.data, chunk.monotonic_timestamps,
                            received_timestamps=chunk.monotonic_timestamps + 1700000000)
    with ContinuousRecorder(ReceivedSource()) as recorder:
        assert recorder.wait_for_samples(12, timeout=1)
    data, timestamps = recorder.snapshot()
    received = recorder.snapshot_received_timestamps()
    np.testing.assert_array_equal(received, timestamps + 1700000000)
    path = save_mi_recording(tmp_path / "raw.npz", continuous=data, timestamps=timestamps,
                            received_timestamps=received, epochs=data[None], labels=["left_hand"],
                            trials=[TrialRecord(0, 0, "left_hand", 0, 12, 0)], sample_rate=10,
                            channel_names=("C3", "C4"), subject_id="S01", session_id="raw",
                            configuration={"backend": "brainflow"})
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["received_timestamps"], received)


def test_recorder_releases_source_when_start_is_interrupted():
    class InterruptedSource(FiniteSource):
        def start(self):
            self.running = True
            raise KeyboardInterrupt
    source = InterruptedSource()
    with pytest.raises(KeyboardInterrupt):
        ContinuousRecorder(source).start()
    assert not source.running


def test_recorder_releases_started_thread_on_stop_signal(monkeypatch):
    import signal
    import threading

    original_start = threading.Thread.start

    def start_and_interrupt(thread):
        original_start(thread)
        signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(threading.Thread, "start", start_and_interrupt)
    source = FiniteSource()
    recorder = ContinuousRecorder(source)
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            recorder.start()
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    assert recorder._thread is None
    assert recorder._stop_event.is_set()
    assert not source.running


def test_recorder_preserves_start_error_if_cleanup_fails():
    class BrokenSource(FiniteSource):
        def start(self):
            raise RuntimeError("start failure")

        def stop(self):
            raise RuntimeError("cleanup failure")

    with pytest.raises(RuntimeError, match="start failure"):
        ContinuousRecorder(BrokenSource()).start()


def test_second_recorder_cannot_close_source_owned_by_first():
    from bci_maze.lk_mini.source import _SourceAlreadyStarted

    class OwnedSource(FiniteSource):
        def start(self):
            if self.running:
                raise _SourceAlreadyStarted("Source already started")
            super().start()

    source = OwnedSource()
    with ContinuousRecorder(source) as first:
        with pytest.raises(RuntimeError, match="already started"):
            ContinuousRecorder(source).start()
        assert source.running
        assert first.wait_for_samples(12, timeout=1)
    assert not source.running


def test_recorder_reports_a_stalled_stream_as_not_fresh(monkeypatch):
    class StallingSource(FiniteSource):
        stalled = False

        def read(self, timeout=0.25):
            if self.stalled:
                return EEGChunk(np.empty((2, 0)), np.empty(0))
            self.position = 0  # endless stream until the stall
            return super().read(timeout)

    source = StallingSource()
    monkeypatch.setattr("bci_maze.lk_mini.recording.STREAM_FRESHNESS_SECONDS", 0.05)
    with ContinuousRecorder(source) as recorder:
        assert recorder.wait_for_samples(4, timeout=1)
        assert recorder.fresh
        source.stalled = True
        time.sleep(0.2)
        assert not recorder.fresh and not recorder.recovering
