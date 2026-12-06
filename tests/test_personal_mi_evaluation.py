from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def evaluation():
    path = Path(__file__).resolve().parents[1] / "scripts/evaluate_personal_mi.py"
    spec = importlib.util.spec_from_file_location("personal_mi_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_same_block_number_in_different_runs_stays_separate(evaluation):
    labels = np.array(["left_hand", "right_hand"] * 3 + ["right_hand"])
    groups = np.array(["runA::block=0"] * 2 + ["runB::block=0"] * 2
                      + ["runC::block=0"] * 2 + ["runD::block=0"])
    folds, problems = evaluation.make_folds(labels, groups)
    assert not problems
    assert len(folds) == 4
    assert sorted(index for _, test, _ in folds for index in test) == list(range(7))
    for train, test, details in folds:
        assert set(groups[train]).isdisjoint(groups[test])
        assert len(set(groups[test])) == 1
        assert min(details["train_class_counts"].values()) >= 2
    assert folds[-1][2]["test_class_counts"] == {"left_hand": 0, "right_hand": 1}


def test_single_group_has_no_trial_fallback(evaluation):
    labels = np.array(["left_hand", "right_hand"] * 4)
    folds, problems = evaluation.make_folds(labels, np.repeat("one_run_block", 8))
    assert folds == []
    assert problems


def test_insufficient_training_class_blocks_group_evaluation(evaluation):
    labels = np.array(["left_hand", "right_hand"] * 5 + ["right_hand"] * 2)
    groups = np.array(["balanced_run"] * 10 + ["short_right_a", "short_right_b"])
    folds, problems = evaluation.make_folds(labels, groups)
    assert len(folds) == 3
    assert problems
    held_balanced = next(details for _, _, details in folds if details["test_groups"] == ["balanced_run"])
    assert held_balanced["train_class_counts"] == {"left_hand": 0, "right_hand": 2}


@pytest.mark.parametrize("endpoint", [-187500.015625, 187500.0])
def test_adc_endpoint_is_excluded_even_without_constant_channel(evaluation, endpoint):
    rng = np.random.default_rng(19)
    active, baseline = rng.normal(size=(8, 1000)), rng.normal(size=(8, 500))
    active[2, 7] = endpoint
    result = evaluation.screen_trial(active, baseline, False, 24, evaluation.LEGACY_CHANNEL_NAMES)
    assert not result["keep"]
    assert result["reasons"] == ["active_adc_rail"]
    assert result["active"]["adc_rail_samples"] == {"C3": 1}


def test_constant_nonfinite_and_manual_artifact_have_distinct_reasons(evaluation):
    rng = np.random.default_rng(22)
    active, baseline = rng.normal(size=(8, 1000)), rng.normal(size=(8, 500))
    baseline[3] = 0
    active[0, 4] = np.nan
    result = evaluation.screen_trial(active, baseline, True, 24, evaluation.LEGACY_CHANNEL_NAMES)
    assert not result["keep"]
    assert set(result["reasons"]) == {"manual_artifact", "active_nonfinite", "baseline_constant_channel"}
    assert result["baseline"]["constant_channels"] == ["Cz"]


def test_each_fold_fits_a_new_pipeline_and_single_class_test_has_null_ba(evaluation, monkeypatch):
    labels = np.array(["left_hand", "right_hand"] * 3 + ["right_hand"])
    groups = np.array(["a"] * 2 + ["b"] * 2 + ["c"] * 2 + ["d"])
    values = np.arange(len(labels), dtype=float)[:, None, None]
    folds, problems = evaluation.make_folds(labels, groups)
    assert not problems
    pipelines = []

    class Pipeline:
        classes_ = np.array(evaluation.CLASSES)

        def fit(self, x, y):
            self.training_indices = set(x[:, 0, 0].astype(int))
            pipelines.append(self)

        def predict(self, x):
            test = x[:, 0, 0].astype(int)
            assert self.training_indices.isdisjoint(test)
            return labels[test]

        def predict_proba(self, x):
            return np.asarray([[.8, .2] if label == "left_hand" else [.2, .8] for label in self.predict(x)])

    monkeypatch.setattr(evaluation, "build_csp_lda_pipeline", lambda config: Pipeline())
    predicted, probability, details = evaluation.cv_predict(values, labels, folds, evaluation.MIModelConfig(), details=True)
    assert len(pipelines) == len({id(pipeline) for pipeline in pipelines}) == 4
    np.testing.assert_array_equal(predicted, labels)
    assert probability.shape == (7, 2)
    assert details[-1]["balanced_accuracy"] is None
    assert details[-1]["accuracy"] == 1.0


def test_candidate_reload_preserves_predictions_and_control_status(evaluation, tmp_path):
    from bci_maze.lk_mini.game_control import model_control_provenance

    rng = np.random.default_rng(8)
    epochs = rng.normal(size=(8, 8, 1000))
    labels = np.array(["left_hand"] * 4 + ["right_hand"] * 4)
    rhythm = np.sin(2 * np.pi * 10 * np.arange(1000) / 250)
    epochs[:4, 2] += 3 * rhythm
    epochs[4:, 4] += 3 * rhythm
    config = evaluation.MIModelConfig()
    pipeline = evaluation.build_csp_lda_pipeline(config)
    pipeline.fit(epochs, labels)
    bundle = evaluation.MIModelBundle(pipeline, config, evaluation.LEGACY_CHANNEL_NAMES,
                                      tuple(pipeline.classes_), "TEST", ("recording.npz",),
                                      metadata={"provenance": dict(data_origin="hardware_recorded", calibration_passed=False)})
    destination = tmp_path / "candidate.joblib"
    evaluation.save_model_bundle(bundle, {"status": "offline_candidate"}, destination)
    loaded = evaluation.load_model_bundle(destination)
    np.testing.assert_array_equal(bundle.predict_proba(epochs, 250, evaluation.LEGACY_CHANNEL_NAMES),
                                  loaded.predict_proba(epochs, 250, evaluation.LEGACY_CHANNEL_NAMES))
    assert loaded.provenance["calibration_passed"] is False
    control = model_control_provenance(loaded)
    assert control["calibration_passed"] is False
    assert control["control_validated"] is False
    assert control["unvalidated_control_override"] is False


def test_permutations_preserve_group_counts_and_refit_every_fold(evaluation, monkeypatch):
    labels = np.array(["left_hand", "right_hand"] * 3 + ["right_hand"])
    groups = np.array(["a"] * 2 + ["b"] * 2 + ["c"] * 2 + ["d"])
    values = np.repeat(np.arange(len(labels), dtype=float)[:, None, None], 1000, axis=2)
    origins = [dict(file=f"run-{group}.npz", trial_index=index, run_id=f"run-{group}",
                    block=0, group_id=group) for index, group in enumerate(groups)]
    fitted = []

    class Pipeline:
        classes_ = np.array(evaluation.CLASSES)

        def fit(self, x, target):
            assert not hasattr(self, "training_indices")
            self.training_indices = x[:, 0, 0].astype(int)
            self.training_labels = target.copy()
            fitted.append(self)

        def predict(self, x):
            test = x[:, 0, 0].astype(int)
            assert set(self.training_indices).isdisjoint(test)
            return labels[test]

        def predict_proba(self, x):
            return np.asarray([[.8, .2] if value == "left_hand" else [.2, .8] for value in self.predict(x)])

    monkeypatch.setattr(evaluation, "build_csp_lda_pipeline", lambda config: Pipeline())
    result = evaluation.evaluate(values, labels, groups, origins, permutations=16, seed=42, name="block_task")
    assert result["status"] == "completed"
    n_folds = len(result["folds"])
    assert len(fitted) == len({id(pipeline) for pipeline in fitted}) == 17 * n_folds
    for iteration in range(17):
        reconstructed = np.empty_like(labels)
        seen = set()
        for pipeline in fitted[iteration * n_folds:(iteration + 1) * n_folds]:
            for index, value in zip(pipeline.training_indices, pipeline.training_labels):
                if index in seen:
                    assert reconstructed[index] == value
                reconstructed[index] = value
                seen.add(index)
        assert seen == set(range(len(labels)))
        for group in np.unique(groups):
            selected = groups == group
            assert evaluation.counts(reconstructed[selected]) == evaluation.counts(labels[selected])
        assert reconstructed[-1] == "right_hand"
    permutation = result["permutation"]
    assert permutation["mixed_groups"] == 3
    assert permutation["single_class_fixed_groups"] == 1
    assert len(permutation["null_scores"]) == 16
    assert permutation["observed_score"] == 1.0
    expected = (1 + sum(value >= result["balanced_accuracy"] for value in permutation["null_scores"])) / 17
    assert permutation["p_value"] == expected


def test_summary_uses_selected_subject_and_actual_permutation_settings(evaluation, tmp_path):
    permutation = dict(n=16, seed=17, null_mean=.5, p_value=1 / 17,
                       single_class_fixed_groups=0, mixed_groups=2, permutable_trials=6)
    report = dict(subject_id="S09", task="motor_imagery", status="completed", n_trials=6,
                  layout="core8", channel_names=list(evaluation.LEGACY_CHANNEL_NAMES),
                  class_counts={"left_hand": 3, "right_hand": 3}, model_path="S09/imagery/candidate.joblib",
                  block_task=dict(status="completed", balanced_accuracy=.75, permutation=permutation),
                  block_baseline_control=dict(status="completed", balanced_accuracy=.5,
                                              permutation={**permutation, "p_value": .6}),
                  run_task_secondary=dict(status="unavailable", reasons=["需要至少两个含保留试次的完整组。" ]))
    insufficient = {**report, "task": "motor_execution", "model_path": "S09/motor/candidate.joblib",
                    "block_task": dict(status="unavailable", reasons=["需要至少两个含保留试次的完整组。"]),
                    "block_baseline_control": dict(status="unavailable")}
    evaluation.write_summary([report, insufficient], tmp_path, [])
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "16 次、种子 17" in text
    assert "200 次" not in text and "种子 42" not in text
    assert all(subject not in text for subject in ("S01", "S02", "S03", "S04"))
    assert "S09 真实握拳保留 6 次，已保存全量拟合候选；分组评价数据不足" in text
    assert "需要至少两个含保留试次的完整组。" in text
    assert "共保存 2 份候选模型" in text
