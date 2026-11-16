"""Summarize transport timing evidence stored in LK recordings and device checks.

Reads `received_timestamps`, `segment_ids` and recovery metadata from NPZ files
and reports arrival batches, in-segment arrival pauses, the effective sample
rate of long segments, recovery causes, worker cleanup times and the sample age
at each task start.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np


def _percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {"count": int(array.size), "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)), "max": float(array.max())}


def analyze(paths: list[Path], *, batch_gap: float = 0.02, long_segment_seconds: float = 30.0) -> dict:
    batches, pauses, rates, cue_ages, cleanup, skipped = [], [], [], [], [], []
    causes, stats = Counter(), Counter()
    files = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            if "received_timestamps" not in saved.files or "segment_ids" not in saved.files:
                skipped.append(str(path))
                continue
            received = np.asarray(saved["received_timestamps"], dtype=np.float64)
            segments = np.asarray(saved["segment_ids"])
            rate = float(np.asarray(saved["sample_rate"]).item())
            if "metadata_json" in saved.files:
                metadata = json.loads(str(saved["metadata_json"].item()))
                events = metadata.get("recovery_events", [])
                stats.update({key: value for key, value in metadata.get("recovery_stats", {}).items()
                              if isinstance(value, (int, float))})
                configuration = metadata.get("configuration", {})
                cue_ages += [trial["cue_sample_age"] for trial in metadata.get("trials", [])
                             if trial.get("cue_sample_age") is not None]
                cue_ages += [phase["last_sample_age"] for attempt in configuration.get("attempt_history", [])
                             for phase in attempt.get("phase_timings", [])
                             if phase.get("phase") == "active" and phase.get("last_sample_age") is not None]
            else:
                events = json.loads(str(saved["recovery_events_json"].item())) if "recovery_events_json" in saved.files else []
                if "recovery_stats_json" in saved.files:
                    stats.update(json.loads(str(saved["recovery_stats_json"].item())))
        files += 1
        for event in events:
            if event.get("type") == "disconnected":
                causes[re.sub(r"[\d.]+", "N", str(event.get("reason", "")))[:60]] += 1
            elif event.get("type") == "worker_exited":
                match = re.search(r"cleanup took ([\d.]+) s", str(event.get("reason", "")))
                if match:
                    cleanup.append(float(match.group(1)))
        for segment in np.unique(segments):
            arrival = received[segments == segment]
            if arrival.size < 2 or not np.isfinite(arrival).all():
                continue
            intervals = np.diff(arrival)
            edges = np.flatnonzero(intervals > batch_gap)
            batches += np.diff(np.r_[0, edges + 1, arrival.size]).tolist()
            pauses += intervals[intervals > 0.3].tolist()
            if arrival[-1] - arrival[0] >= long_segment_seconds:
                rates.append({"file": path.name, "segment_id": int(segment), "samples": int(arrival.size),
                              "effective_rate_hz": float((arrival.size - 1) / (arrival[-1] - arrival[0])),
                              "nominal_rate_hz": rate})
    pause_array = np.asarray(pauses)
    return {
        "files": files, "skipped_without_transport_arrays": skipped,
        "arrival_batch_samples": _percentiles(batches),
        "in_segment_arrival_pauses": {
            "over_0.3_s": int(pause_array.size), "over_0.5_s": int(np.count_nonzero(pause_array > 0.5)),
            "over_1_s": int(np.count_nonzero(pause_array > 1.0)), "over_2_s": int(np.count_nonzero(pause_array > 2.0)),
            "max_seconds": float(pause_array.max()) if pause_array.size else 0.0,
        },
        "long_segment_rates": rates,
        "disconnect_causes": dict(causes), "recovery_stats_total": dict(stats),
        "worker_cleanup_seconds": _percentiles(cleanup),
        "sample_age_at_task_start_seconds": _percentiles(cue_ages),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path, help="NPZ files or folders searched recursively")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted({file for item in args.recordings
                    for file in (item.rglob("*.npz") if item.is_dir() else [item])})
    report = json.dumps(analyze(paths), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
