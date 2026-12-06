"""Read-only analysis of S03 saturation and recovery in the 2026-10-31 archive.

Run with .venv-mi/Scripts/python.exe scripts/maintenance/diagnose_s03_20261031.py.
Outputs go to outputs/diagnosis_20261104; recordings and runtime code are untouched.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "outputs/diagnosis_20261104"
TZ = timezone(timedelta(hours=8))
CENTRAL = ("C3", "Cz", "C4")
PRIMARY_NAME = "experiment-motor-20261031-160005-8fe9d428.npz"
SCALING_URL = "https://raw.githubusercontent.com/brainflow-dev/brainflow/5.22.2/src/board_controller/openbci/cyton_daisy_wifi.cpp"


def stamp(epoch):
    return datetime.fromtimestamp(float(epoch), TZ).isoformat(timespec="milliseconds")


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def equal_runs(values):
    """Maximal runs of exactly equal finite values, including singletons."""
    values = np.asarray(values)
    if not len(values):
        return []
    changes = np.flatnonzero(values[1:] != values[:-1]) + 1
    edges = np.r_[0, changes, len(values)]
    return [(int(a), int(b), float(values[a])) for a, b in zip(edges[:-1], edges[1:])
            if np.isfinite(values[a])]


def clock_anchors(metadata):
    offsets = []

    def visit(value):
        if isinstance(value, dict):
            for prefix in ("started", "ended", "requested"):
                if prefix + "_at" in value and prefix + "_monotonic" in value:
                    offsets.append(value[prefix + "_at"] - value[prefix + "_monotonic"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(metadata["configuration"])
    if not offsets:
        raise ValueError("This diagnosis needs saved wall-clock/monotonic anchors")
    return dict(epoch_minus_monotonic_median=float(np.median(offsets)), n_anchors=len(offsets),
                offset_min=float(min(offsets)), offset_max=float(max(offsets)))


def analyze_file(path, role):
    with np.load(path, allow_pickle=False) as z:
        fields = list(z.files)
        data, timestamps, segment_ids = z["continuous"], z["timestamps"], z["segment_ids"]
        metadata = json.loads(str(z["metadata_json"]))
        channels = z["channel_names"].astype(str).tolist()
        rate = int(z["sample_rate"])
    config = metadata["configuration"]
    gain = config["gain"]
    negative_rail = float(np.float32(-(2**23) * 4.5 / (2**23 - 1) / gain * 1e6))
    positive_rail = float(np.float32(4.5 / gain * 1e6))
    clock = clock_anchors(metadata)
    offset = clock["epoch_minus_monotonic_median"]
    events = [dict(e, local_time=stamp(e["time_monotonic"] + offset))
              for e in metadata.get("recovery_events", [])]
    attempts = config.get("attempt_history", [])
    phases, cursors = [], []
    for attempt in attempts:
        for phase in attempt.get("phase_timings", []):
            phases.append(dict(phase, attempt_index=attempt["attempt_index"],
                               planned_slot=attempt["planned_slot"], label=attempt["label"],
                               attempt_status=attempt["status"]))
            for count_key, mono_key in (("start_sample", "requested_monotonic"),
                                        ("stop_sample", "ended_monotonic")):
                if count_key in phase and mono_key in phase:
                    cursors.append((phase[count_key], phase[mono_key]))
        if "end_sample_count" in attempt and "ended_monotonic" in attempt:
            cursors.append((attempt["end_sample_count"], attempt["ended_monotonic"]))
    for wait in config.get("stable_wait_history", []):
        if "sample_count" in wait and "ended_monotonic" in wait:
            cursors.append((wait["sample_count"], wait["ended_monotonic"]))

    def point(index):
        index = int(index)
        nominal = float(timestamps[index])
        before = [e for e in events if e["time_monotonic"] <= nominal]
        after = [e for e in events if e["time_monotonic"] > nominal]
        lower = [time for count, time in cursors if count <= index]
        upper = [time for count, time in cursors if count > index]
        return dict(sample=index, segment_id=int(segment_ids[index]),
                    nominal_timestamp=nominal, nominal_local_time=stamp(nominal + offset),
                    recorder_observation_bounds={
                        "after_monotonic": max(lower) if lower else None,
                        "by_monotonic": min(upper) if upper else None,
                        "after_local_time": stamp(max(lower) + offset) if lower else None,
                        "by_local_time": stamp(min(upper) + offset) if upper else None},
                    previous_recovery_event=before[-1] if before else None,
                    next_recovery_event=after[0] if after else None,
                    phases_by_saved_sample=[{key: p[key] for key in (
                        "attempt_index", "planned_slot", "label", "attempt_status", "phase",
                        "start_sample", "stop_sample", "requested_monotonic", "ended_monotonic") if key in p}
                        for p in phases if p.get("start_sample", len(timestamps)) <= index < p.get("stop_sample", -1)])

    def channel_stats(values, name):
        finite = values[np.isfinite(values)]
        unique, counts = np.unique(finite, return_counts=True)
        dominant = int(np.argmax(counts)) if len(counts) else None
        return dict(name=name, n_samples=len(values), finite_samples=len(finite),
                    min_uv=float(finite.min()) if len(finite) else None,
                    max_uv=float(finite.max()) if len(finite) else None,
                    unique_finite_values=len(unique),
                    whole_window_constant=bool(len(values) > 0 and len(finite) == len(values) and len(unique) == 1),
                    dominant_value_uv=float(unique[dominant]) if dominant is not None else None,
                    dominant_value_samples=int(counts[dominant]) if dominant is not None else 0,
                    dominant_value_fraction=float(counts[dominant]/len(values)) if dominant is not None else None,
                    negative_full_scale_samples=int(np.count_nonzero(values == negative_rail)),
                    negative_full_scale_fraction=float(np.mean(values == negative_rail)) if len(values) else None,
                    positive_full_scale_samples=int(np.count_nonzero(values == positive_rail)),
                    positive_full_scale_fraction=float(np.mean(values == positive_rail)) if len(values) else None,
                    total_full_scale_samples=int(np.count_nonzero((values == negative_rail) | (values == positive_rail))),
                    total_full_scale_fraction=float(np.mean((values == negative_rail) | (values == positive_rail))) if len(values) else None)

    segments = []
    edges = np.r_[0, np.flatnonzero(segment_ids[1:] != segment_ids[:-1]) + 1, len(segment_ids)]
    channel_runs = {name: [] for name in channels}
    for start, stop in zip(edges[:-1], edges[1:]):
        if start == stop:
            continue
        start, stop = int(start), int(stop)
        statistics = []
        for channel, name in enumerate(channels):
            summary = channel_stats(data[channel, start:stop], name)
            runs = []
            for a, b, value in equal_runs(data[channel, start:stop]):
                if b-a < 2:
                    continue
                run = dict(start_sample=start+a, stop_sample=start+b, n_samples=b-a,
                           nominal_sample_seconds=(b-a)/rate, value_uv=value,
                           negative_full_scale=value == negative_rail,
                           positive_full_scale=value == positive_rail,
                           full_scale=value in (negative_rail, positive_rail),
                           first=point(start+a), last=point(start+b-1))
                runs.append(run)
                channel_runs[name].append(run)
            summary["constant_runs"] = runs
            summary["constant_run_samples"] = sum(r["n_samples"] for r in runs)
            statistics.append(summary)
        segments.append(dict(segment_id=int(segment_ids[start]), start_sample=start, stop_sample=stop,
                             n_samples=stop-start, nominal_sample_seconds=(stop-start)/rate,
                             first=point(start), last=point(stop-1), channels=statistics))

    statistics = []
    for channel, name in enumerate(channels):
        summary = channel_stats(data[channel], name)
        for endpoint, mask in (
                ("negative", data[channel] == negative_rail),
                ("positive", data[channel] == positive_rail),
                ("total", (data[channel] == negative_rail) | (data[channel] == positive_rail))):
            hits, misses = np.flatnonzero(mask), np.flatnonzero(~mask)
            terminal = int(misses[-1]+1) if len(misses) else 0
            summary[f"first_{endpoint}_full_scale"] = point(hits[0]) if len(hits) else None
            summary[f"last_{endpoint}_full_scale"] = point(hits[-1]) if len(hits) else None
            summary[f"terminal_all_{endpoint}_full_scale_start"] = point(terminal) if terminal < data.shape[1] else None
            summary[f"terminal_all_{endpoint}_full_scale_samples"] = data.shape[1]-terminal
        summary.update(constant_run_count=len(channel_runs[name]),
                       constant_run_samples=sum(r["n_samples"] for r in channel_runs[name]),
                       first_constant_run=channel_runs[name][0] if channel_runs[name] else None,
                       last_constant_run=channel_runs[name][-1] if channel_runs[name] else None)
        statistics.append(summary)

    transitions = []
    for previous, current in zip(segments[:-1], segments[1:]):
        a, b = previous["stop_sample"] - 1, current["start_sample"]
        transition = dict(previous_segment=previous["segment_id"], next_segment=current["segment_id"],
                          previous_last=point(a), next_first=point(b), central={})
        for name in CENTRAL:
            channel = channels.index(name)
            transition["central"][name] = dict(previous_last_uv=float(data[channel, a]), next_first_uv=float(data[channel, b]))
            for endpoint in ("negative", "positive", "total"):
                transition["central"][name][f"previous_entire_segment_at_{endpoint}_full_scale"] = previous["channels"][channel][f"{endpoint}_full_scale_fraction"] == 1
                transition["central"][name][f"next_entire_segment_at_{endpoint}_full_scale"] = current["channels"][channel][f"{endpoint}_full_scale_fraction"] == 1
                transition["central"][name][f"next_segment_{endpoint}_full_scale_fraction"] = current["channels"][channel][f"{endpoint}_full_scale_fraction"]
        transitions.append(transition)

    return dict(path=relative(path), role=role, subject=metadata["subject_id"],
                session=metadata["session_id"], task=config["task"], backend=config["backend"],
                sample_rate=rate, gain=gain, reference=metadata["reference"], channels=channels,
                raw_samples=data.shape[1], raw_sample_seconds=data.shape[1]/rate,
                expected_negative_full_scale_uv_float32=negative_rail,
                expected_positive_full_scale_uv_float32=positive_rail,
                fields_present=fields,
                fields_missing=["raw_packet_bytes", "raw_ADC_counts", "package_counters", "received_timestamps", "LED_state"],
                clock_conversion=clock, channel_statistics=statistics, segments=segments,
                segment_transitions=transitions, recovery_stats=metadata.get("recovery_stats"),
                recovery_event_counts=dict(Counter(e["type"] for e in events)),
                failure_reasons=dict(Counter(e["reason"] for e in events if e["type"] == "disconnected")),
                recovery_events=events, attempts=attempts, phase_intervals=phases,
                trial_summary=metadata["trial_summary"], collection_summary=config.get("collection_summary")), (data, timestamps, segment_ids)


def plot_primary(record, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    data, timestamps, _ = arrays
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    origin = record["recovery_events"][0]["time_monotonic"]
    offset = record["clock_conversion"]["epoch_minus_monotonic_median"]
    rail = record["expected_negative_full_scale_uv_float32"]
    colors = {"C3": "#2765ad", "Cz": "#b35b13", "C4": "#16806a"}
    fig, axes = plt.subplots(6, 1, figsize=(15, 12), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, .8, 1.05, .85]}, layout="constrained")
    for row, name in enumerate(CENTRAL):
        channel = record["channels"].index(name)
        axis = axes[row]
        for segment in record["segments"]:
            a, b = segment["start_sample"], segment["stop_sample"]
            axis.plot(timestamps[a:b]-origin, data[channel, a:b]/1000, lw=1.25, color=colors[name], zorder=3)
        axis.axhline(rail/1000, color="#9fa7ad", lw=.6, ls="--", zorder=0)
        axis.set_ylabel(name + "\n(mV)")
        axis.grid(alpha=.15)
        axis.set_ylim(-205, 5)
    fig.suptitle("S03 · 16:00:05 握拳记录：固定电压与重连时间线", fontsize=17, weight="bold")
    axes[0].set_title("波形 / 保存段采用每段重建的采样时钟；恢复事件 / 提示阶段采用程序单调时钟。空白处没有保存样本。",
                      loc="left", fontsize=10, color="#536173", pad=10)
    onset = record["channel_statistics"][record["channels"].index("C3")]["terminal_all_negative_full_scale_start"]
    axes[0].annotate("C3 持续固定：样本 8474\n基线阶段；此后 33,310 个样本", xy=(onset["nominal_timestamp"]-origin, rail/1000),
                     xytext=(100, -65), arrowprops={"arrowstyle": "->", "color": "#455365"}, fontsize=10)
    axes[1].text(.985, .82, "Cz / C4：全部 41,784 个样本 = −187500.015625 μV", transform=axes[1].transAxes,
                 ha="right", color="#8a2734")
    for row, name in enumerate(CENTRAL):
        channel = record["channels"].index(name)
        for segment in record["segments"]:
            a, b = segment["start_sample"], segment["stop_sample"]
            axes[3].broken_barh([(timestamps[a]-origin, (b-a)/record["sample_rate"])], (row-.32, .64), facecolors="#e3e8ec")
            for run in segment["channels"][channel]["constant_runs"]:
                axes[3].broken_barh([(run["first"]["nominal_timestamp"]-origin, run["nominal_sample_seconds"])],
                                    (row-.32, .64), facecolors="#bf263c" if run["negative_full_scale"] else
                                    "#2765ad" if run["positive_full_scale"] else "#ae8b20")
    axes[3].set_yticks(range(3), CENTRAL)
    axes[3].set_ylabel("恒定片段")
    axes[3].set_ylim(2.45, -1.05)
    axes[3].legend(handles=[Patch(color="#e3e8ec", label="已有样本"), Patch(color="#bf263c", label="负满量程恒定"),
                             Patch(color="#2765ad", label="正满量程恒定"), Patch(color="#ae8b20", label="其他恒定值")],
                   loc="upper right", ncol=4, fontsize=9)

    recovery_open = None
    for event in record["recovery_events"]:
        t = event["time_monotonic"] - origin
        if event["type"] == "disconnected" and recovery_open is None:
            recovery_open = t
        if recovery_open is not None and event["type"] in ("recovered", "stopped", "failed"):
            axes[4].broken_barh([(recovery_open, t-recovery_open)], (1.65, .65), facecolors="#f3c9cf")
            recovery_open = None
        if event["type"] == "disconnected":
            color = "#8141a6" if "discontinuity" in event["reason"] else "#bf263c"
            axes[4].plot(t, 2, marker="|", color=color, ms=14, mew=1.3)
        if event["type"] == "recovered":
            axes[4].plot(t, 2, marker="v", color="#16806a", ms=5)
    for segment in record["segments"]:
        first, length = segment["first"]["nominal_timestamp"]-origin, segment["nominal_sample_seconds"]
        axes[4].broken_barh([(first, length)], (.65, .65), facecolors="#93bed1")
        if length > 3:
            axes[4].text(first+length/2, .975, str(segment["segment_id"]), ha="center", va="center", fontsize=9)
    axes[4].set_yticks([1, 2], ["保存段号", "恢复过程"])
    axes[4].set_ylim(.4, 3.0)
    axes[4].legend(handles=[Patch(color="#f3c9cf", label="故障至重新收到样本 / 停止"),
                             Line2D([], [], color="#8141a6", marker="|", linestyle="", label="包序不连续"),
                             Line2D([], [], color="#16806a", marker="v", linestyle="", label="重新收到样本")],
                   loc="upper right", ncol=3, fontsize=9)
    phase_color = {"baseline": "#8795a3", "cue": "#e5bc4d", "active": "#4c82b9", "rest": "#d9dde2"}
    for phase in record["phase_intervals"]:
        start, stop = phase.get("requested_monotonic"), phase.get("ended_monotonic")
        if start is not None and stop is not None:
            axes[5].broken_barh([(start-origin, stop-start)], (0, 1), facecolors=phase_color[phase["phase"]])
    axes[5].set_yticks([.5], ["提示阶段"])
    axes[5].set_ylim(-.2, 1.9)
    axes[5].legend(handles=[Patch(color=phase_color[key], label=name) for key, name in
                            (("baseline", "基线"), ("cue", "方向提示"), ("active", "握拳"))],
                   loc="upper right", ncol=3, fontsize=9)
    axes[-1].set_xlabel(f"距首次连接请求的秒数（0 = {stamp(origin+offset)[11:23]}，UTC+8）")
    axes[-1].set_xlim(0, record["recovery_events"][-1]["time_monotonic"]-origin+2)
    path = DESTINATION / "s03_motor_160005_timeline.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return relative(path)


def plot_comparison(records):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(14, 17), layout="constrained")
    titles = {"total": "正负两端合计", "negative": "负端点 −187500.015625 μV", "positive": "正端点 +187500.0 μV"}
    for axis, endpoint in zip(axes, ("total", "negative", "positive")):
        matrix = [[channel[f"{endpoint}_full_scale_fraction"] for channel in record["channel_statistics"]] for record in records]
        image = axis.imshow(np.asarray(matrix)*100, vmin=0, vmax=100, cmap="YlOrRd", aspect="auto")
        axis.set_xticks(range(16), records[0]["channels"])
        axis.set_yticks(range(len(records)), [r["subject"] + " · " + Path(r["path"]).name.split("-")[3] + " · " +
                                             ("握拳" if r["task"] == "motor_execution" else "想象") for r in records])
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                label = "100" if value == 1 else ">99.9" if value > .999 else f"{value*100:.1f}" if value else "0"
                axis.text(j, i, label, ha="center", va="center", fontsize=8,
                          color="white" if value > .65 else "#342c2c")
        axis.set_title(titles[endpoint], fontsize=13, loc="left", pad=10)
        fig.colorbar(image, ax=axis, shrink=.8, label="端点样本 / 全部保存样本（%）")
    fig.suptitle("各记录逐通道双端满量程比例（%，gain 24 / 250 Hz / SRB2）", fontsize=16)
    path = DESTINATION / "s03_and_neighbors_full_scale.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return relative(path)


def main():
    paths = [(p, "S03") for p in sorted((ROOT / "data/recordings/S03").glob("*20261031*.npz"))]
    paths += [(ROOT / "data/recordings/S02" / name, "preceding_S02") for name in (
        "experiment-motor-20261031-154721-3ec754c0.npz", "experiment-imagery-20261031-155135-daacfd26.npz")]
    paths += [(p, "following_S04") for p in sorted((ROOT / "data/recordings/S04").glob("*20261031*.npz"))]
    paths.sort(key=lambda item: item[0].name.split("-")[3])
    records, primary_arrays = [], None
    for path, role in paths:
        record, arrays = analyze_file(path, role)
        records.append(record)
        if path.name == PRIMARY_NAME:
            primary, primary_arrays = record, arrays
    DESTINATION.mkdir(parents=True, exist_ok=True)
    report = dict(diagnosis_version=2, date_of_recordings="2026-10-31", records=records,
        methods={
            "constant_run": "Maximal exactly-equal finite samples, length >= 2, split at every saved segment boundary. Index intervals are [start, stop). No amplitude threshold.",
            "duration": "n_samples / sample_rate is represented sample duration. It excludes gaps between saved segments.",
            "full_scale": "Negative endpoint = float32(-2**23 * 4.5 / (2**23 - 1) / configured_gain * 1e6); positive endpoint = float32(4.5 / configured_gain * 1e6). Both compare exact stored float32 values. Total is their union; positive and negative counts are disjoint.",
            "scaling_source": SCALING_URL,
            "nominal_time": "NPZ timestamps use a sample-rate clock reconstructed separately for each connection segment. These are not original ADC or packet reception times.",
            "clock_conversion": "Median(saved epoch seconds - saved monotonic seconds), using all configuration phase and attempt anchors; offset range is retained.",
            "observation_bounds": "Saved sample-count snapshots bound when a sample entered the recorder: after the latest snapshot with count <= index and by the earliest snapshot with count > index. Bounds may be absent at file edges.",
            "phase_alignment": "phases_by_saved_sample uses the actual phase-request / phase-end sample cursors. Event neighbors use the reconstructed nominal sample clock and remain distinguishable from cursor observation bounds.",
            "source_pipeline": "source.py BrainFlowSource.read validates integer package counters in [0,255], then modulo-256 increments of 1 before returning EEGChunk. ContinuousRecorder copies returned data after timestamp checks. save_mi_recording casts to float32; no constant-value substitution is present.",
            "missing": "The NPZ stores neither original packet bytes, counters, ADC integers nor receive timestamps. Independent packet-sequence replay and LED/event correlation require those missing observations."},
        figures=[plot_primary(primary, primary_arrays), plot_comparison(records)])
    destination = DESTINATION / "s03_raw_timeline.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"report": relative(destination), "figures": report["figures"], "records": len(records),
                      "S03_records": sum(r["subject"] == "S03" for r in records)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
