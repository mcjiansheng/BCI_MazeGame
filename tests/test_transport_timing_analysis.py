import numpy as np

from bci_maze.lk_mini.recording import TrialRecord, save_mi_recording
from scripts.maintenance.analyze_transport_timing import analyze


def test_transport_summary_reads_batches_pauses_rates_and_recovery_evidence(tmp_path):
    rate, count = 250, 250 * 40
    # Samples arrive in batches of 25; one 0.8 s pause without loss; segment 1 follows a reconnect.
    arrival = np.repeat(np.arange(count // 25) * 0.1, 25) + np.tile(np.arange(25) * 1e-4, count // 25)
    arrival[5000:] += 0.8
    segments = np.r_[np.zeros(8750, dtype=np.int64), np.ones(1250, dtype=np.int64)]
    path = save_mi_recording(
        tmp_path / "S01" / "run.npz", continuous=np.zeros((2, count)), timestamps=np.arange(count) / rate,
        epochs=np.zeros((1, 2, 1000)), labels=["left_hand"],
        trials=[TrialRecord(0, 0, "left_hand", 0, 1000, 1.0, cue_sample_age=0.04)],
        sample_rate=rate, channel_names=("C3", "C4"), subject_id="S01", session_id="run",
        configuration={"backend": "brainflow"}, segment_ids=segments, received_timestamps=arrival,
        recovery_stats={"gaps": 1, "sequence_gaps": 2},
        recovery_events=[{"type": "disconnected", "reason": "No EEG samples for 3 seconds"},
                         {"type": "worker_exited", "reason": "cleanup took 1.250 s"}],
    )
    report = analyze([path])
    assert report["files"] == 1
    assert report["arrival_batch_samples"]["median"] == 25
    assert report["in_segment_arrival_pauses"]["over_0.5_s"] == 1
    assert report["long_segment_rates"][0]["segment_id"] == 0
    assert abs(report["long_segment_rates"][0]["effective_rate_hz"] - 8749 / (arrival[8749] - arrival[0])) < 1e-9
    assert report["disconnect_causes"] == {"No EEG samples for N seconds": 1}
    assert report["recovery_stats_total"]["sequence_gaps"] == 2
    assert report["worker_cleanup_seconds"]["max"] == 1.25
    assert report["sample_age_at_task_start_seconds"]["max"] == 0.04
