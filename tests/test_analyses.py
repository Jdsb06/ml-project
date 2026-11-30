"""Method checks: ranking ties, probability units, paired permutations and coverage."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis_common import ROOT, OUT, pareto_mask, sample_indices
from src.analysis_B import decile_table, grouped_rates
from src.analysis_F import change_feature, permutation_auc, rank_comparison
from src.explain import explain, feature_groups


class AdditiveProbability:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = .1 + .2 * X.a.to_numpy() + .3 * X.b.to_numpy()
        return np.column_stack([1-p, p])


def test_deciles_are_balanced_and_conserve_defaults():
    y = np.tile([0, 0, 0, 1], 25)
    p = np.linspace(.01, .99, len(y))
    table = decile_table(y, p)
    assert table.rows.eq(10).all()
    assert table.defaults.sum() == y.sum()
    assert table.population_fraction.iloc[-1] == 1
    assert table.cumulative_gain.iloc[-1] == 1
    assert table.mean_probability.is_monotonic_decreasing


def test_tied_probabilities_have_reproducible_source_independent_deciles():
    y = np.r_[np.ones(50), np.zeros(50)]
    table = decile_table(y, np.ones(100)/2)
    assert table.defaults.between(1, 9).all()  # no pure source-ordered early default bins
    pd.testing.assert_frame_equal(table, decile_table(y, np.ones(100)/2))


def test_grouped_rates_include_missing_and_wilson_bounds():
    f = pd.DataFrame({"target": [0, 1, 1, 0], "grade": ["A", "A", None, "B"]})
    t = grouped_rates(f, "grade", np.array([.1, .3, .5, .2]))
    assert t.rows.sum() == len(f) and "Unknown" in t.group.values
    assert (t.actual_low <= t.actual_rate).all() and (t.actual_high >= t.actual_rate).all()
    assert t.set_index("group").loc["A", "predicted_rate"] == pytest.approx(.2)


def test_pareto_frontier_rejects_dominated_points_and_keeps_duplicates():
    np.testing.assert_array_equal(pareto_mask([1, 2, 3, 1], [.7, .6, .8, .7]), [True, False, True, True])


def test_shared_sampling_is_reproducible_and_stratified():
    y = np.r_[np.zeros(800), np.ones(200)]
    a, b = sample_indices(y, 100), sample_indices(y, 100)
    np.testing.assert_array_equal(a, b)
    assert len(a) == 100 and y[a].sum() == 20


def test_known_additive_probability_shapley_and_nonmutation():
    model = AdditiveProbability()
    reference = pd.DataFrame({"a": [0., 1.], "b": [0., 0.]})
    saved = reference.copy(deep=True)
    result = explain(model, {"a": 1., "b": 1.}, background=reference, n_permutations=4)
    assert result["probability"] == pytest.approx(.6)
    assert result["base_value"] == pytest.approx(.2)
    assert result["contributions"] == pytest.approx({"a": .1, "b": .3})
    assert abs(result["additivity_residual"]) < 1e-12
    pd.testing.assert_frame_equal(reference, saved)


def test_shapley_rejects_omitted_active_features_and_bad_groups():
    ref = pd.DataFrame({"a": [0.], "b": [0.]})
    with pytest.raises(ValueError, match="not additive"):
        explain(AdditiveProbability(), {"a": 1., "b": 1.}, background=ref, groups={"a": ["a"]})
    with pytest.raises(ValueError, match="disjoint"):
        explain(AdditiveProbability(), {"a": 1., "b": 1.}, background=ref, groups={"a": ["a"], "again": ["a"]})


def test_grouped_feature_edits_preserve_grade_and_fico_consistency():
    f = pd.DataFrame({"grade": ["B"], "sub_grade": ["B2"], "fico_range_low": [680.], "fico_range_high": [684.]})
    groups = feature_groups(f)
    g = change_feature(f, "risk_grade", "D", groups)
    assert g.grade.iloc[0] == "D" and g.sub_grade.iloc[0] == "D3"
    q = change_feature(f, "fico", 720, groups)
    assert q.fico_range_high.iloc[0] - q.fico_range_low.iloc[0] == 4
    assert f.grade.iloc[0] == "B"


def test_permutation_is_paired_reproducible_and_uses_positive_class():
    f = pd.DataFrame({"a": np.tile([0., 1.], 100), "b": np.zeros(200)})
    y = f.a.to_numpy(dtype=int)
    a = permutation_auc(AdditiveProbability(), f, y, {"a": ["a"], "b": ["b"]})
    b = permutation_auc(AdditiveProbability(), f, y, {"a": ["a"], "b": ["b"]})
    pd.testing.assert_frame_equal(a, b)
    assert a.loc[a.feature.eq("b"), "auc_drop"].eq(0).all()
    assert a.loc[a.feature.eq("a"), "auc_drop"].mean() > .3


def test_rank_comparison_handles_shared_tied_tail():
    f = pd.DataFrame([{"model_id": m, "feature": str(i), "mean_auc_drop": 25-i}
                      for m in ["one", "two"] for i in range(25)])
    ranks, top, full = rank_comparison(f)
    assert top.loc["one", "two"] == pytest.approx(1)
    assert full.loc["one", "two"] == pytest.approx(1)
    assert ranks.shape == (25, 2)


def test_permutation_preserves_validated_wrapper_probability_semantics():
    from src.model_loading import RawPredictor
    from src.evaluate import roc_auc
    from src.tune import positive_probability
    frame = pd.DataFrame({"a": np.tile(["0", "1"], 100), "b": ["0"]*200})
    y = frame.a.astype(int).to_numpy()
    schema = {"required_columns": ["a", "b"], "columns": {
        "a": {"kind": "numeric"}, "b": {"kind": "numeric"}}}
    wrapped = RawPredictor(AdditiveProbability(), schema)
    actual = permutation_auc(wrapped, frame, y, {"a": ["a"]})
    baseline = roc_auc(y, positive_probability(wrapped, frame))
    for repeat in range(3):
        changed = frame.copy()
        changed["a"] = frame.a.iloc[np.random.RandomState(42 + repeat).permutation(len(frame))].to_numpy()
        expected = baseline - roc_auc(y, positive_probability(wrapped, changed))
        assert actual.loc[actual.repeat.eq(repeat), "auc_drop"].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("name", [entry["model_id"] for entry in
    json.loads((ROOT / "models/model_registry.json").read_text())["models"]])
def test_reusable_explain_reconstructs_real_final_artifacts(name):
    from src.model_loading import load_model
    if not (ROOT / "models/final" / f"{name}.joblib").exists():
        pytest.skip("Local model artifacts must be transferred or reproduced.")
    model = load_model(name)
    train_path = ROOT / "data/processed/train.parquet"
    if train_path.is_file():
        train = pd.read_parquet(train_path).drop(columns="target")
        row = train.iloc[[0]]
        result = explain(model, row, background=train.iloc[1:3], n_permutations=2)
        assert abs(result["additivity_residual"]) < 1e-6
    else:
        row = pd.DataFrame([{key: spec["training_default"] for key, spec in model.schema["columns"].items()}])
        row = row.assign(loan_amnt=15000.0)
    default = explain(model, row, n_permutations=2)
    assert abs(default["additivity_residual"]) < 1e-6


def test_real_analysis_artifacts_cover_entire_registry_when_available():
    if not (OUT / "verification.json").exists():
        pytest.skip("Execute all real Checkpoint 5 analyses before final coverage audit.")
    expected = {e["model_id"] for e in json.loads((ROOT / "models/model_registry.json").read_text())["models"]}
    for analysis, file in [("analysis_B", "prediction_metrics.csv"), ("analysis_C", "efficiency.csv"),
                           ("analysis_F", "permutation_summary.csv")]:
        table = pd.read_csv(OUT / analysis / file)
        assert set(table.model_id) == expected
    fits = pd.read_csv(OUT / "analysis_C/training_repeats.csv")
    assert fits.groupby("model_id").size().eq(3).all()
    checks = pd.read_csv(OUT / "analysis_F/local_additivity_checks.csv")
    assert checks.groupby("model_id").size().eq(3).all()
    assert checks.additivity_residual.abs().lt(1e-6).all()
