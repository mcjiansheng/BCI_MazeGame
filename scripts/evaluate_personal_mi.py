"""Offline fixed-protocol evaluation of the 2026-10-31 personal EEG recordings.

Read original NPZ files, screen acquisition faults before fitting, and retain
file/run identity in every split. Outputs stay separate from deployed models.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bci_maze.lk_mini.model import (
    MIModelBundle, MIModelConfig, build_csp_lda_pipeline, load_model_bundle, save_model_bundle,
)
from bci_maze.lk_mini.quality import assess_signal_quality
from bci_maze.lk_mini.source import DEFAULT_CHANNEL_NAMES, LEGACY_CHANNEL_NAMES

CLASSES = ("left_hand", "right_hand")
TASKS = ("motor_imagery", "motor_execution")
SOURCES = {
    "brainflow_scale": "https://github.com/brainflow-dev/brainflow/blob/5.22.2/src/board_controller/openbci/cyton_daisy_wifi.cpp#L110-L129",
    "brainflow_signed_24bit": "https://github.com/brainflow-dev/brainflow/blob/5.22.2/src/utils/inc/custom_cast.h#L11-L18",
    "adc_data_format_page_38": "https://www.ti.com/lit/ds/symlink/ads1299.pdf#page=38",
}


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path.resolve())


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def counts(labels) -> dict[str, int]:
    return {label: int(np.count_nonzero(np.asarray(labels) == label)) for label in CLASSES}


def rail_limits(gain: int) -> tuple[float, float]:
    """BrainFlow Cyton conversion followed by the recorder's float32 storage."""
    scale = 4.5 / (2**23 - 1) / gain * 1e6
    return float(np.float32(-(2**23) * scale)), float(np.float32((2**23 - 1) * scale))


def screen_trial(active: np.ndarray, baseline: np.ndarray, artifact: bool, gain: int, channels: tuple[str, ...]) -> dict:
    lower, upper = rail_limits(gain)
    phases = {}
    reasons = []
    if artifact:
        reasons.append("manual_artifact")
    for phase, data in (("active", active), ("baseline", baseline)):
        finite = np.isfinite(data).all(axis=1)
        constant = np.ptp(data, axis=1) == 0
        rail_samples = np.sum((data <= lower) | (data >= upper), axis=1)
        phases[phase] = dict(
            nonfinite_channels=[name for name, flag in zip(channels, ~finite) if flag],
            constant_channels=[name for name, flag in zip(channels, constant) if flag],
            adc_rail_samples={name: int(n) for name, n in zip(channels, rail_samples) if n},
            quality=[dict(channel=name, **quality.to_dict()) for name, quality
                     in zip(channels, assess_signal_quality(data, 250))],
        )
        if not finite.all():
            reasons.append(f"{phase}_nonfinite")
        if constant.any():
            reasons.append(f"{phase}_constant_channel")
        if rail_samples.any():
            reasons.append(f"{phase}_adc_rail")
    return dict(keep=not reasons, reasons=reasons, **phases)


def collect_inputs(args):
    records, trial_rows, block_rows, omitted = [], [], [], []
    for path in sorted(args.recordings_root.glob(f"S0*/*{args.date}*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata_json"].item()))
            subject = metadata["subject_id"]
            configuration = metadata["configuration"]
            task = configuration.get("task", metadata.get("task", "unspecified"))
            provenance = metadata["provenance"]
            if subject not in args.subjects or task not in args.tasks:
                omitted.append(dict(file=relative(path), subject=subject, task=task,
                                    reason="subject_or_task_not_selected", n_trials=len(saved["epochs"])))
                continue
            if provenance["kind"] != "hardware" or configuration["backend"] != "brainflow":
                raise ValueError(f"{path}: expected hardware BrainFlow recording")
            active = np.asarray(saved["epochs"], dtype=np.float64)
            baseline = np.asarray(saved["baseline_epochs"], dtype=np.float64)
            labels = saved["labels"].astype(str)
            blocks = saved["blocks"].astype(int)
            artifacts = saved["artifact"].astype(bool)
            channels = tuple(saved["channel_names"].astype(str))
            rate = int(saved["sample_rate"].item())
            if (channels != DEFAULT_CHANNEL_NAMES or rate != 250 or metadata["units"] != "uV"
                    or active.shape != (len(labels), 16, 1000) or baseline.shape != (len(labels), 16, 500)):
                raise ValueError(f"{path}: this protocol requires 16 ordered channels, 250 Hz, 4 s task and 2 s baseline")
            if not set(labels).issubset(CLASSES):
                raise ValueError(f"{path}: unexpected class labels")
            selection = [channels.index(name) for name in args.channels]
            active, baseline = active[:, selection], baseline[:, selection]
            gain = int(configuration["gain"])
            name = relative(path)
            run_id = name
            rows = []
            for index, (epoch, base, mark) in enumerate(zip(active, baseline, artifacts)):
                screened = screen_trial(epoch, base, bool(mark), gain, args.channels)
                row = dict(file=name, run_id=run_id, subject=subject, task=task,
                           session=metadata["session_id"], block=int(blocks[index]), trial_index=index,
                           group_id=f"{run_id}::block={blocks[index]}", label=labels[index],
                           **screened)
                trial_rows.append(row)
                rows.append(row)
            keep = np.asarray([row["keep"] for row in rows], dtype=bool)
            record = dict(file=name, subject=subject, task=task, session=metadata["session_id"],
                          n_trials=len(labels), retained_trials=int(keep.sum()), class_counts=counts(labels),
                          retained_class_counts=counts(labels[keep]), provenance=provenance,
                          gain=gain, adc_rail_uv=list(rail_limits(gain)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          active=active[keep], baseline=baseline[keep], labels=labels[keep],
                          origins=[row for row in rows if row["keep"]])
            records.append(record)
            for block in np.unique(blocks):
                indices = np.flatnonzero(blocks == block)
                reasons = Counter(reason for index in indices for reason in rows[index]["reasons"])
                block_rows.append(dict(file=name, subject=subject, task=task, session=metadata["session_id"],
                                       block=int(block), input_left=int(np.sum(labels[indices] == CLASSES[0])),
                                       input_right=int(np.sum(labels[indices] == CLASSES[1])),
                                       retained_left=int(np.sum((labels[indices] == CLASSES[0]) & keep[indices])),
                                       retained_right=int(np.sum((labels[indices] == CLASSES[1]) & keep[indices])),
                                       exclusion_reasons=dict(reasons)))
    return records, trial_rows, block_rows, omitted


def make_folds(labels: np.ndarray, groups: np.ndarray):
    groups = np.asarray(groups).astype(str)
    folds, problems = [], []
    if np.unique(groups).size < 2:
        return [], ["需要至少两个含保留试次的完整组。"]
    for number, group in enumerate(np.unique(groups), 1):
        train, test = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        train_counts, test_counts = counts(labels[train]), counts(labels[test])
        details = dict(fold=number, train_groups=np.unique(groups[train]).tolist(), test_groups=[group],
                       train_indices=train.tolist(), test_indices=test.tolist(),
                       train_class_counts=train_counts, test_class_counts=test_counts)
        folds.append((train, test, details))
        if min(train_counts.values()) < 2:
            problems.append(f"第 {number} 折训练集每类不足 2 次：{train_counts}。")
    return folds, problems


def cv_predict(epochs, labels, folds, config, details=False):
    predicted = np.empty(labels.shape, dtype=labels.dtype)
    probabilities = np.empty((len(labels), 2), dtype=float)
    rows = []
    for train, test, fold in folds:
        pipeline = build_csp_lda_pipeline(config)
        pipeline.fit(epochs[train], labels[train])
        predicted[test] = pipeline.predict(epochs[test])
        probabilities[test] = pipeline.predict_proba(epochs[test])[:,
                              [list(pipeline.classes_).index(label) for label in CLASSES]]
        if details:
            rows.append({**fold, "accuracy": float(accuracy_score(labels[test], predicted[test])),
                         "balanced_accuracy": float(balanced_accuracy_score(labels[test], predicted[test]))
                         if set(labels[test]) == set(CLASSES) else None,
                         "confusion_matrix": confusion_matrix(labels[test], predicted[test], labels=CLASSES).tolist()})
    return predicted, probabilities, rows


def evaluate(epochs, labels, groups, origins, *, permutations, seed, name):
    folds, problems = make_folds(labels, groups)
    result = dict(name=name, n_trials=len(labels), class_counts=counts(labels), n_groups=len(np.unique(groups)),
                  folds=[details for _, _, details in folds], method="leave_one_complete_group_out",
                  group_identity="original NPZ path plus original block" if name.startswith("block") else "original NPZ path",
                  class_order=list(CLASSES), chance_balanced_accuracy=0.5)
    if problems or set(labels) != set(CLASSES):
        result.update(status="unavailable", reasons=problems or ["保留试次需要左手和右手两类。"])
        return result
    config = MIModelConfig(epoch_seconds=epochs.shape[-1] / 250)
    prediction, probability, fold_details = cv_predict(epochs, labels, folds, config, details=True)
    observed = float(balanced_accuracy_score(labels, prediction))
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    mixed = [indices for indices in members if np.unique(labels[indices]).size == 2]
    fixed = [indices for indices in members if np.unique(labels[indices]).size == 1]
    null = []
    rng = np.random.default_rng(seed)
    if mixed:
        for iteration in range(permutations):
            shuffled = labels.copy()
            for indices in mixed:
                shuffled[indices] = rng.permutation(labels[indices])
            permuted, _, _ = cv_predict(epochs, shuffled, folds, config)
            null.append(float(balanced_accuracy_score(shuffled, permuted)))
            if (iteration + 1) % 50 == 0:
                print(f"{name}: permutation {iteration + 1}/{permutations}", flush=True)
    permutation = dict(status="completed" if mixed else "unavailable", n=len(null), seed=seed,
                       scheme="shuffle labels within each held-out group; preserve group class counts",
                       mixed_groups=len(mixed), single_class_fixed_groups=len(fixed),
                       permutable_trials=sum(len(indices) for indices in mixed),
                       fixed_label_trials=sum(len(indices) for indices in fixed), null_scores=null,
                       null_mean=float(np.mean(null)) if null else None,
                       p_value=float((1 + np.count_nonzero(np.asarray(null) >= observed)) / (len(null) + 1)) if null else None,
                       observed_score=observed,
                       formula="(1 + count(null >= observed)) / (n + 1)",
                       note="单类别组保持原标签；置乱分布保留这些组与类别的联系。" if fixed else "各组内独立打乱左右标签。")
    if not mixed:
        permutation["reason"] = "全部组仅有一个类别，组内标签没有可置换的位置。"
    result.update(status="completed", config=asdict(config), folds=fold_details,
                  accuracy=float(accuracy_score(labels, prediction)), balanced_accuracy=observed,
                  confusion_matrix=confusion_matrix(labels, prediction, labels=CLASSES).tolist(),
                  permutation=permutation,
                  oof=[dict(file=origin["file"], trial_index=origin["trial_index"], run_id=origin["run_id"],
                            block=origin["block"], group_id=origin["group_id"], true_label=str(true),
                            predicted_label=str(pred), probability_left=float(proba[0]), probability_right=float(proba[1]))
                       for origin, true, pred, proba in zip(origins, labels, prediction, probability)])
    return result


def evaluate_subject(subject, task, selected, args):
    target = args.output_dir / subject / task
    target.mkdir(parents=True, exist_ok=True)
    origins = [row for record in selected for row in record["origins"]]
    input_count = sum(record["n_trials"] for record in selected)
    report = dict(subject_id=subject, task=task, source_kind="hardware", n_input_trials=input_count,
                  n_trials=len(origins), channel_names=list(args.channels), layout=args.layout,
                  training_files=[record["file"] for record in selected if record["retained_trials"]],
                  input_files=[record["file"] for record in selected],
                  candidate_status="offline_candidate", deployed=False,
                  provenance=dict(data_origin="hardware_recorded", task=task,
                                  human_mi_verified=bool(selected) and all(record["provenance"]["human_mi_verified"] is True for record in selected),
                                  calibration_passed=False, control_validated=False,
                                  calibration_status="prospective_control_calibration_not_run"))
    if not origins:
        report.update(status="insufficient_data", reason=f"固定 {len(args.channels)} 通道硬故障筛选后没有保留试次。", class_counts=counts([]))
        dump(target / "report.json", report)
        return report
    active = np.concatenate([record["active"] for record in selected])
    baseline = np.concatenate([record["baseline"] for record in selected])
    labels = np.concatenate([record["labels"] for record in selected])
    blocks = np.asarray([row["group_id"] for row in origins])
    runs = np.asarray([row["run_id"] for row in origins])
    report["class_counts"] = counts(labels)
    report["quality_description"] = {
        phase: {status: sum(any(channel["status"] == status for channel in row[phase]["quality"]) for row in origins)
                for status in ("good", "warning", "bad")} for phase in ("active", "baseline")}
    report["quality_description_definition"] = "每个数值是至少有一条该状态通道的保留试次数，同一试次可同时计入多个状态；该状态仅作波形描述。"
    if min(counts(labels).values()) < 2:
        report.update(status="insufficient_data", reason="拟合二分类候选模型需要每类至少 2 个保留试次。")
        dump(target / "report.json", report)
        return report
    print(f"Evaluating {subject} {task}: {len(labels)} trials, {len(np.unique(blocks))} run/block groups", flush=True)
    for name, values, groups in (("block_task", active, blocks), ("block_baseline_control", baseline, blocks),
                                 ("run_task_secondary", active, runs)):
        result = evaluate(values, labels, groups, origins, permutations=args.permutations, seed=args.seed, name=name)
        report[name] = result
        if result["status"] == "completed":
            write_csv(target / f"{name}_oof.csv", result["oof"])
        dump(target / "report.json", report)
    config = MIModelConfig()
    pipeline = build_csp_lda_pipeline(config)
    pipeline.fit(active, labels)
    bundle = MIModelBundle(pipeline, config, args.channels, tuple(pipeline.classes_), subject,
                           tuple(report["training_files"]), metadata={"provenance": report["provenance"]})
    before = bundle.predict_proba(active, 250, args.channels)
    report.update(status="completed", config=asdict(config), model_path=relative(target / "candidate.joblib"))
    save_model_bundle(bundle, report, target / "candidate.joblib")
    loaded = load_model_bundle(target / "candidate.joblib")
    after = loaded.predict_proba(active, 250, args.channels)
    if not np.array_equal(before, after):
        raise RuntimeError(f"{subject} {task}: probabilities changed after model reload")
    report["reload_check"] = dict(passed=True, trials=len(active), max_absolute_probability_difference=float(np.max(np.abs(before - after))))
    dump(target / "candidate.json", report)
    dump(target / "report.json", report)
    return report


def write_summary(reports: list[dict], output_dir: Path, trials: list[dict]) -> None:
    def percentage(value):
        return "—" if value is None else f"{value * 100:.6f}%"

    def p_value(value):
        return "—" if value is None else f"{value:.9f}"

    layout = reports[0]["layout"]
    channels = "、".join(reports[0]["channel_names"])
    lines = ["# 个人模型离线评估", "",
             f"本轮使用固定 {layout} 布局：{channels}。"
             "主 core-8 布局在标签无关质量盘点后、任何交叉验证分数计算前固定，统一用于所选受试者。"
             "16 通道质量对照清单位于 `../full16/`。", "",
             "任务模型采用 4 秒片段、250 Hz、7–30 Hz 四阶带通、4 个 CSP 分量和收缩 LDA。"
             "主评价按原始 NPZ 文件加组号留一组，每折重新拟合完整模型；测试组含单一类别时，"
             "该折 BA 留空，所有留出预测合并后计算平衡准确率（BA）。", ""]
    for task, title in (("motor_imagery", "运动想象主结果"), ("motor_execution", "真实握拳对照")):
        if not any(report["task"] == task for report in reports):
            continue
        lines += [f"## {title}", "",
                  "| 受试者 | 保留左 / 右 | 任务 BA | 任务置乱均值 | 任务 p | 基线 BA | 基线 p |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for report in reports:
            if report["task"] != task:
                continue
            primary, baseline = report.get("block_task", {}), report.get("block_baseline_control", {})
            null = primary.get("permutation", {})
            count = report["class_counts"]
            lines.append(f"| {report['subject_id']} | {count['left_hand']} / {count['right_hand']} | "
                         f"{percentage(primary.get('balanced_accuracy'))} | {percentage(null.get('null_mean'))} | "
                         f"{p_value(null.get('p_value'))} | {percentage(baseline.get('balanced_accuracy'))} | "
                         f"{p_value(baseline.get('permutation', {}).get('p_value'))} |")
        lines.append("")
    for report in reports:
        title = "运动想象" if report["task"] == "motor_imagery" else "真实握拳"
        if report["status"] == "insufficient_data":
            lines += [f"{report['subject_id']} {title}保留 {report['n_trials']} 次，未拟合模型：{report['reason']}", ""]
        elif report["block_task"]["status"] == "unavailable":
            lines += [f"{report['subject_id']} {title}保留 {report['n_trials']} 次，已保存全量拟合候选；"
                      "分组评价数据不足：" + " ".join(report["block_task"]["reasons"]), ""]
    completed = [report["block_task"]["permutation"] for report in reports
                 if report.get("block_task", {}).get("status") == "completed"]
    settings = "/".join(f"{n} 次、种子 {seed}" for n, seed in sorted({(item["n"], item["seed"]) for item in completed}))
    lines += ["## 标签置乱与静息对照", "",
              f"本轮组内标签置乱设置：{settings or '数据不足，未执行'}。"
              "经验 p 值为 `(1 + 置乱 BA ≥ 观察 BA 的次数) / (置乱次数 + 1)`。"
              "组归属和每组类别数量在置乱中保持一致。", "",
              "静息对照使用同一批试次、相同留出组和模型参数，以提示前 2 秒基线预测该试次左右标签。"
              "它与任务模型分别拟合，结果用于观察采集顺序、漂移及任务前状态与标签的联系。"
              "最终候选统一使用 4 秒任务片段。", ""]
    for report in reports:
        primary = report.get("block_task", {})
        permutation = primary.get("permutation", {})
        if permutation.get("single_class_fixed_groups", 0):
            lines += [f"{report['subject_id']} {report['task']} 有 {permutation['single_class_fixed_groups']} 个单类别组，"
                      f"共 {permutation['fixed_label_trials']} 次标签保持固定；其余 {permutation['mixed_groups']} 个混合类别组，"
                      f"共 {permutation['permutable_trials']} 次参与组内置乱。该比较保留了短采集轮次与类别的联系。", ""]
    lines += ["二分类 BA 参考水平为 50%；结果表同时列出实际置乱均值。完整采集轮次留出是辅助评价：", ""]
    for report in reports:
        secondary = report.get("run_task_secondary")
        if secondary:
            result = (f"BA {percentage(secondary['balanced_accuracy'])}，p {p_value(secondary['permutation']['p_value'])}。"
                      if secondary["status"] == "completed" else "数据不足：" + " ".join(secondary["reasons"]))
            lines.append(f"- {report['subject_id']} {report['task']}：{result}")
    lines += ["", "## 硬故障筛选与波形质量", "",
              "硬故障筛选在拟合前执行：排除人工标记伪迹、非有限数值，以及所用通道在基线或任务段恒定、"
              "达到 ADC 端点或越界的试次。24 倍增益下，BrainFlow 换算并存为 float32 后，"
              "负端为 −187500.015625 µV，正端为 +187500.0 µV。筛选不使用左右标签或模型分数。", "",
              "既有 `assess_signal_quality` 对幅度、平直比例和工频干扰的判断另作描述。"
              "下表统计保留试次中，至少有一路状态为 bad 的数量；这些描述没有再次改变筛选或通道布局。", "",
              "| 受试者 | 任务 | 硬筛选保留 | 任务段含 bad | 基线含 bad |",
              "| --- | --- | ---: | ---: | ---: |"]
    for report in reports:
        rows = [row for row in trials if row["subject"] == report["subject_id"]
                and row["task"] == report["task"] and row["keep"]]
        bad = {phase: sum(any(channel["status"] == "bad" for channel in row[phase]["quality"]) for row in rows)
               for phase in ("active", "baseline")}
        title = "运动想象" if report["task"] == "motor_imagery" else "真实握拳"
        lines.append(f"| {report['subject_id']} | {title} | {len(rows)} | {bad['active']} | {bad['baseline']} |")
    lines += ["", "## 保存内容", "",
              "- `inventory.json`、`run_block_quality.csv`：输入文件、受试者、任务、原始组号及筛选计数。",
              "- `trial_screening.json`、`trial_screening.csv`：原始试次位置、筛选原因和逐通道质量。",
              "- `<受试者>/<任务>/report.json`：逐折分组、类别数、置乱分布、混淆矩阵和重载结果。",
              "- `<受试者>/<任务>/*_oof.csv`：每个留出试次的真实标签、预测、概率及来源。",
              "- `<受试者>/<任务>/candidate.joblib`：使用该受试者同任务全部保留试次拟合的候选模型。",
              "", f"本轮共保存 {sum('model_path' in report for report in reports)} 份候选模型。"
              "各文件重载后，在全部训练片段上的预测概率逐点相同。"
              "本轮未执行前瞻游戏校准，模型保存 `calibration_passed=false`，原始 NPZ 的内容校验保持一致。", "",
              "ADC 换算依据：[BrainFlow 5.22.2 CytonDaisyWifi](" + SOURCES["brainflow_scale"] + ")；"
              "[TI ADS1299 数据格式，第 38 页](" + SOURCES["adc_data_format_page_38"] + ")。", ""]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings-root", type=Path, default=ROOT / "data/recordings")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/personal_models_20261104")
    parser.add_argument("--subjects", nargs="+", default=["S01", "S02", "S03", "S04"])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["motor_imagery"])
    parser.add_argument("--layout", choices=("core8", "full16"), default="core8")
    parser.add_argument("--date", default="20261031")
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)
    args.channels = LEGACY_CHANNEL_NAMES if args.layout == "core8" else DEFAULT_CHANNEL_NAMES
    args.output_dir = args.output_dir / args.layout
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, trials, blocks, omitted = collect_inputs(args)
    inventory = dict(created_at=datetime.now(timezone.utc).isoformat(), subjects=args.subjects, tasks=args.tasks,
                     records=[{key: value for key, value in record.items() if key not in {"active", "baseline", "labels", "origins"}}
                              for record in records], omitted_files=omitted,
                     software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                     protocol=dict(layout=args.layout, channels=list(args.channels), sample_rate=250, task_seconds=4, baseline_seconds=2,
                                   filter_hz=[7, 30], filter_order=4, csp_components=4, csp_regularization=0.1,
                                   lda="lsqr with automatic shrinkage", seed=args.seed, permutations=args.permutations,
                                   screening="Label-independent: manual artifact, any nonfinite value, any constant channel in either phase, any float32 ADC endpoint or beyond in either phase.",
                                   quality_descriptors="Existing assess_signal_quality; descriptive only, no threshold-based channel or model selection.",
                                   primary="leave one original NPZ path + block out; train each class >=2, single-class test allowed; pooled OOF BA",
                                   layout_decision="After label-independent quality inventory and before any CV score, the project's existing anatomical core-8 layout was fixed as primary for all subjects; full16 retained as a quality comparison. No score-based channel selection.",
                                   baseline_control="same trials, groups and hyperparameters; 2 s pre-cue baseline, separately fitted pipelines",
                                   secondary="leave one original NPZ file out; all folds must have >=2 training trials per class",
                                   permutation="within each evaluation group; single-class groups remain fixed",
                                   source_urls=SOURCES))
    dump(args.output_dir / "inventory.json", inventory)
    dump(args.output_dir / "trial_screening.json", trials)
    write_csv(args.output_dir / "run_block_quality.csv", blocks)
    write_csv(args.output_dir / "trial_screening.csv", [dict(file=row["file"], subject=row["subject"], task=row["task"],
               session=row["session"], run_id=row["run_id"], block=row["block"], trial_index=row["trial_index"],
               group_id=row["group_id"], label=row["label"], keep=row["keep"], reasons=row["reasons"]) for row in trials])
    if args.inventory_only:
        print(f"Inventory: {len(records)} files; {len(trials)} trials; {sum(row['keep'] for row in trials)} retained", flush=True)
        return 0
    reports = []
    with threadpool_limits(limits=1):
        for subject in args.subjects:
            for task in args.tasks:
                selected = [record for record in records if record["subject"] == subject and record["task"] == task]
                reports.append(evaluate_subject(subject, task, selected, args))
    for record in records:
        if hashlib.sha256((ROOT / record["file"]).read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError(f"Input file changed during evaluation: {record['file']}")
    dump(args.output_dir / "summary.json", dict(reports=reports, input_files_unchanged=True))
    write_summary(reports, args.output_dir, trials)
    print(f"Saved evaluation: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
