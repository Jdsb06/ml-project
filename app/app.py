"""Streamlit demo for the LendingClub benchmark and lending policies."""

import logging
import sys
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.demo import DEMO_PATH, RATIOS, THRESHOLD_STEP, ranking_summary, read_demo, validation_summary
from app.utils import (
    ROOT, input_defaults, load_pipeline, offer_bounds, predict_default, prediction_output,
    prepare_rows, read_registry, score_batch,
)
from src.analysis_common import unwrap
from src.cost import BASE_RATIO, cost_totals
from src.data import SEED
from src.explain import explain, explain_prediction
from src.model_loading import RawPredictor

LOGGER = logging.getLogger(__name__)
TAB_NAMES = ("Predict", "Explain", "Cost & Threshold", "Benchmark", "Data Insights", "Batch")
ACCENT = "#096D68"
REFERENCE = "#9A422D"
CSV_LIMIT = 10_000


@st.cache_resource
def model_resource(model_file, updated_at, checksum):
    return load_pipeline(model_file, checksum=checksum)


@st.cache_data
def registry_data(updated_at):
    return read_registry()


@st.cache_data
def demo_data(updated_at, registry):
    return read_demo(DEMO_PATH, registry)


@st.cache_data
def score_data(name, updated_at):
    return pd.read_parquet(ROOT / "results" / f"{name}_scores.parquet")


@st.cache_data
def form_data(fit_through, updated_at):
    train = pd.read_parquet(ROOT / "data" / "processed" / "train.parquet")
    fit = train.loc[train["issue_year"].le(fit_through)]
    background = fit.drop(columns="target").sample(n=8, random_state=SEED)
    return (*input_defaults(fit), background, offer_bounds(fit))


@st.cache_data
def benchmark_rankings(test, model_ids):
    return {key: ranking_summary(test["target"], test[key]) for key in model_ids}


@st.cache_data
def model_policy(target, scores):
    return validation_summary(target, scores)


def load_model(record):
    path = ROOT / "models" / record["file"]
    return model_resource(record["file"], path.stat().st_mtime_ns, record.get("artifact_sha256"))


def inline_chart(frame):
    # Inline chart data travels with the spec on slider and model reruns.
    return alt.Chart(alt.InlineData(values=frame.to_dict("records")))


def threshold_tab(summary, validation_rows, model_id, cohort, threshold_transfer):
    st.subheader("Approval policy")
    st.caption(f"Cost and approval figures use the {cohort} validation cohort.")
    if threshold_transfer:
        st.caption("This model uses a cutoff learned with the same recipe fitted through 2015. The scoring model was refitted through 2016.")
    ratio = st.slider("Cost ratio · approved default to declined paid loan", RATIOS.start, RATIOS.stop - 1, BASE_RATIO,
                      format="%d:1", key="cost_ratio")
    curve = pd.DataFrame({key: summary[key] for key in ("threshold", "fp", "fn")}).set_index("threshold")
    curve["cost"] = cost_totals(curve["fn"], curve["fp"], ratio)
    optimum = summary["optimum"][str(ratio)]
    use_optimum = st.checkbox("Use validation-optimal threshold for predictions", value=True,
                              key="use_cost_optimum")
    manual = st.slider("Manual decision threshold", 0.0, 1.0,
                       value=0.5, step=THRESHOLD_STEP, format="%.3f",
                       disabled=use_optimum, key=f"threshold_{model_id}")
    threshold = optimum if use_optimum else round(manual, 3)
    policy = curve.loc[threshold]
    selected_cost = policy["cost"]
    declined = policy["fp"] + summary["defaults"] - policy["fn"]
    approval_rate = 1 - declined / validation_rows
    optimum_cost = curve.at[optimum, "cost"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Validation optimum", f"{optimum:.3%}")
    col2.metric("Selected policy cost", f"{selected_cost:,.0f} units")
    col3.metric("Selected approval rate", f"{approval_rate:.1%}")

    chart = inline_chart(curve[["cost"]].reset_index()).mark_line(color=ACCENT, strokeWidth=2).encode(
        x=alt.X("threshold:Q", title="Default probability threshold", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("cost:Q", title="Validation cost (units)"),
        tooltip=[alt.Tooltip("threshold:Q", format=".3%"), alt.Tooltip("cost:Q", format=",.0f")],
    )
    markers = pd.DataFrame({"threshold": [optimum], "cost": [optimum_cost]})
    if optimum != threshold:
        markers.loc[1] = [threshold, selected_cost]
    anchors = inline_chart(markers).encode(x="threshold:Q")
    rules = anchors.mark_rule(color=REFERENCE, strokeDash=[6, 4])
    points = anchors.mark_point(color=REFERENCE, filled=True, size=70).encode(
        y="cost:Q", tooltip=[alt.Tooltip("threshold:Q", format=".3%"), alt.Tooltip("cost:Q", format=",.0f")],
    )
    st.altair_chart((chart + rules + points).properties(height=315), use_container_width=True)
    st.caption("Dashed markers show the validation minimum and, when different, the selected threshold.")
    return threshold


def prediction_tab(pipeline, cutoff, defaults, numeric, choices, bounds):
    st.subheader("Score a loan offer")
    st.caption("Fields start at training medians or modes. Enter percent values as points, such as 12.5.")
    loan, borrower, credit = st.columns(3)
    with loan:
        st.markdown("**Loan terms**")
        amount = st.number_input("Loan amount ($)", value=float(defaults["loan_amnt"]), step=500.0, format="%.2f")
        term = st.selectbox("Term", choices["term"], index=choices["term"].index(defaults["term"]))
        rate = st.number_input("Interest rate (%)", value=float(defaults["int_rate"]), step=0.1)
        grade = st.selectbox("LendingClub grade", choices["grade"],
                             index=choices["grade"].index(defaults["grade"]))
        purpose = st.selectbox("Loan purpose", choices["purpose"],
                               index=choices["purpose"].index(defaults["purpose"]),
                               format_func=lambda name: name.replace("_", " ").title())
    with borrower:
        st.markdown("**Borrower profile**")
        income = st.number_input("Annual income ($)", value=float(defaults["annual_inc"]),
                                 step=1000.0, format="%.2f")
        dti = st.number_input("Debt-to-income ratio (%)", value=float(defaults["dti"]), step=0.5)
        employment = st.selectbox("Employment length", choices["emp_length"],
                                  index=choices["emp_length"].index(defaults["emp_length"]))
        home = st.selectbox("Home ownership", choices["home_ownership"],
                           index=choices["home_ownership"].index(defaults["home_ownership"]))
    with credit:
        st.markdown("**Credit history**")
        median_fico = float(defaults[["fico_range_low", "fico_range_high"]].mean())
        fico = st.number_input("FICO score", value=median_fico, step=1.0)
        utilization = st.number_input("Revolving utilization (%)", value=float(defaults["revol_util"]), step=1.0)
        accounts = st.number_input("Open accounts", value=int(defaults["open_acc"]))
        delinquencies = st.number_input("Delinquencies in the past 2 years", value=int(defaults["delinq_2yrs"]))

    inputs = {
        "loan_amnt": amount, "term": term, "int_rate": rate, "grade": grade,
        "annual_inc": income, "dti": dti, "emp_length": employment, "home_ownership": home,
        "purpose": purpose, "fico": fico, "revol_util": utilization, "open_acc": accounts,
        "delinq_2yrs": delinquencies,
    }
    submitted = st.button("Score loan", type="primary")
    if submitted or inputs != st.session_state.get("scored_inputs"):
        st.session_state.pop("loan_row", None)
        st.session_state.pop("loan_explanation", None)
        st.session_state.pop("scored_inputs", None)
    if submitted:
        try:
            st.session_state["loan_row"] = prepare_rows(pd.DataFrame([inputs]), defaults, numeric, choices, bounds)
            st.session_state["scored_inputs"] = inputs
        except ValueError as error:
            st.error(str(error).split(" Check CSV or form row(s)", 1)[0])

    row = st.session_state.get("loan_row")
    if row is None:
        return None
    try:
        probability = predict_default(pipeline, row)
    except (ValueError, RuntimeError) as error:
        st.error(f"Could not score this loan. {error}")
        return None
    score = prediction_output(probability, cutoff).iloc[0]
    col1, col2, col3 = st.columns(3)
    col1.metric("Default probability", f"{score['default_probability']:.2%}")
    col2.metric("Risk band", score["risk_band"])
    col3.metric("Decision", score["decision"])
    st.caption(f"Decline at {cutoff:.3%} or higher. Demo bands are low below 10%, moderate from 10% to below 25%, and high from 25%.")
    return row


def explanation_tab(pipeline, model_id, row, background):
    st.subheader("Why this score changed")
    if row is None:
        st.info("Score a loan in Predict to explain it here.")
        return
    reference = "a synthetic offer built from training medians and modes" if background is None else "eight training loans"
    st.caption(f"SHAP estimates how each feature group shifts default probability relative to {reference}.")
    if st.button("Calculate SHAP", key="calculate_shap"):
        try:
            with st.spinner("Calculating local contributions…"):
                if isinstance(pipeline, RawPredictor):
                    import shap

                    result = explain(pipeline, row, background=background)
                    features = result["contributions"]
                    explanation = shap.Explanation(
                        values=np.asarray(list(features.values())), base_values=result["base_value"],
                        feature_names=list(features),
                    )
                else:
                    explanation = explain_prediction(pipeline, row, background)
                st.session_state["loan_explanation"] = (model_id, explanation)
        except Exception:
            LOGGER.exception("SHAP calculation failed for %s", model_id)
            st.error("Could not calculate SHAP for this prediction. Try scoring the loan again.")
    stored = st.session_state.get("loan_explanation")
    if stored and stored[0] == model_id:
        import shap

        explanation = stored[1]
        axis = shap.plots.waterfall(explanation, max_display=9, show=False)
        figure = axis.figure
        # SHAP's tight bounding box can grow excessively for near-zero changes.
        figure.subplots_adjust(left=0.30, right=0.87, top=0.86, bottom=0.15)
        if np.abs(explanation.values).max() < 1e-6:
            st.caption("This offer gives the same modeled risk as the reference. Change an input and score again to compare.")
            for axes in figure.axes:
                axes.set_xlim(explanation.base_values - 0.01, explanation.base_values + 0.01)
        st.pyplot(figure, use_container_width=False, bbox_inches=None, dpi=140)
        plt.close(figure)


def compare_offer(models, selected, pipeline, row):
    if row is None or not st.checkbox("Compare scores for this offer", key="compare_offer"):
        return
    alternatives = [model_id for model_id in models if model_id != selected]
    comparison = st.selectbox("Comparison model", alternatives, format_func=lambda key: models[key]["label"])
    try:
        scores = [predict_default(estimator, row)[0]
                  for estimator in (pipeline, load_model(models[comparison]))]
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not compare the two scores. {error}")
        return
    st.dataframe(pd.DataFrame({
        "Model": [models[key]["label"] for key in (selected, comparison)],
        "Default probability": [f"{score:.2%}" for score in scores],
        "Calibration": [models[key].get("calibration_method", "uncalibrated").title()
                        for key in (selected, comparison)],
    }), hide_index=True, use_container_width=True)


def ranking_chart(data, x_title, y_title):
    return inline_chart(data).mark_line(strokeWidth=1.5).encode(
        x=alt.X("x:Q", title=x_title, scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("y:Q", title=y_title, scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("model:N", title="Model", scale=alt.Scale(scheme="tableau20"),
                        legend=alt.Legend(orient="bottom", columns=2)),
        order="sequence:Q",
        tooltip=["model:N", alt.Tooltip("x:Q", title=x_title, format=".3f"),
                 alt.Tooltip("y:Q", title=y_title, format=".3f")],
    )


def benchmark_tab(models, ranking, default_model, test_rows, test_default_rate):
    st.subheader("Held-out model benchmark")
    st.caption(f"{test_rows:,} loans issued after 2016 · {test_default_rate:.2%} observed default rate. "
               "F1, precision and recall use a 0.50 threshold. PR-AUC is average precision. "
               "Inference timing covers the full test set.")
    rows = [
        {"Model": record["label"], "Validation ROC-AUC": record["validation_roc_auc"],
         **record["test_metrics"], "Fit (s)": record["train_seconds"], "Inference (s)": record["inference_seconds"]}
        for record in models.values()
    ]
    table = pd.DataFrame(rows).rename(columns={
        "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1", "precision": "Precision",
        "recall": "Recall", "ks": "KS", "brier": "Brier",
    }).sort_values("Validation ROC-AUC", ascending=False)
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        column: st.column_config.NumberColumn(format="%.4f") for column in table.columns if column != "Model"
    })
    leader = max(models, key=lambda key: models[key]["test_metrics"]["roc_auc"])
    selected = st.multiselect("Models to plot", list(models), default=list(dict.fromkeys([default_model, leader])),
                              format_func=lambda key: models[key]["label"], key="benchmark_models")
    if not selected:
        return

    def curve_frame(name):
        return pd.DataFrame(
            [(x, y, sequence, models[key]["label"]) for key in selected
             for sequence, (x, y) in enumerate(ranking[key][name])],
            columns=["x", "y", "sequence", "model"],
        )

    roc, pr = curve_frame("roc"), curve_frame("pr")
    left, right = st.columns(2)
    with left:
        st.markdown("**ROC curves**")
        st.altair_chart(ranking_chart(roc, "False positive rate", "True positive rate").properties(height=280),
                        use_container_width=True)
    with right:
        st.markdown("**Precision–recall curves**")
        st.altair_chart(ranking_chart(pr, "Recall", "Precision").properties(height=280),
                        use_container_width=True)


def insights_tab(models):
    st.subheader("LendingClub data and PCA")
    figures = {
        "Loan outcomes by issue year": "01_cohort_outcomes.png",
        "Default rates by loan segment": "02_segment_default_rates.png",
        "Feature drift by cohort": "08_cohort_feature_drift.png",
    }
    chosen = st.selectbox("EDA figure", figures)
    path = ROOT / "figures" / "eda" / figures[chosen]
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info("Run notebooks/01_eda.ipynb to regenerate the EDA figures.")
    st.markdown("**Cumulative variance in the PCA pipeline**")
    try:
        pipeline, _ = unwrap(load_model(models["pca_logistic"]))
        pca = pipeline.named_steps["pca"]
        frame = pd.DataFrame({
            "components": np.arange(1, pca.n_components_ + 1),
            "variance": pca.explained_variance_ratio_.cumsum(),
        })
        chart = inline_chart(frame).mark_line(color=ACCENT, strokeWidth=2).encode(
            x=alt.X("components:Q", title="Retained components"),
            y=alt.Y("variance:Q", title="Cumulative explained variance", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            tooltip=["components:Q", alt.Tooltip("variance:Q", format=".2%")],
        )
        st.altair_chart(chart.properties(height=255), use_container_width=True)
        st.caption(f"The fitted pipeline retained {pca.n_components_} components, "
                   f"explaining {frame['variance'].iloc[-1]:.2%} of training variance.")
    except (OSError, KeyError, ValueError) as error:
        st.warning(f"PCA figure is unavailable. {error}")


def batch_tab(pipeline, model_id, cutoff, defaults, numeric, choices, bounds):
    st.subheader("Score a CSV")
    st.caption(f"Use LendingClub field names. Missing cells use training defaults. "
               f"Score up to {CSV_LIMIT:,} rows with the selected model and threshold.")
    example = pd.DataFrame([{
        field: defaults[field] for field in ("loan_amnt", "term", "int_rate", "annual_inc", "dti", "grade")
    }])
    st.download_button("Download example CSV", example.to_csv(index=False), "loan_example.csv", "text/csv")
    upload = st.file_uploader("Loan applications CSV", type=["csv"], key="loan_upload")
    if upload is None:
        return
    signature = (upload.file_id, model_id, cutoff)
    if st.button("Score CSV", type="primary"):
        st.session_state.pop("batch_results", None)
        try:
            data = pd.read_csv(upload, nrows=CSV_LIMIT + 1)
            if len(data) > CSV_LIMIT:
                raise ValueError(f"Upload no more than {CSV_LIMIT:,} rows per file.")
            results = score_batch(pipeline, data, cutoff, defaults, numeric, choices, bounds)
            st.session_state["batch_results"] = (signature, results)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(f"Could not score this file. {error}")
    saved = st.session_state.get("batch_results")
    if saved and saved[0] == signature:
        results = saved[1]
        unit = "loan row" if len(results) == 1 else "loan rows"
        st.success(f"Scored {len(results):,} {unit}.")
        st.dataframe(results.head(50), hide_index=True, use_container_width=True)
        st.download_button("Download predictions", results.to_csv(index=False),
                           "loan_predictions.csv", "text/csv")


def main():
    st.set_page_config(page_title="LendingClub Loan Default", layout="wide")
    st.title("LendingClub loan default")
    st.caption("Team Morpheus · Historical loan benchmark and offer-stage scoring demo")
    try:
        registry_path = ROOT / "models" / "app_model_registry.json"
        registry = registry_data(registry_path.stat().st_mtime_ns)
        models = registry["models"]
        fit_file = ROOT / "data" / "processed" / "train.parquet"
        score_files = [ROOT / "results" / f"{name}_scores.parquet" for name in ("validation", "test")]
        local_replay = all(path.is_file() for path in (fit_file, *score_files))
        if local_replay:
            defaults, numeric, choices, background, bounds = form_data(
                registry["fit_through_year"], fit_file.stat().st_mtime_ns,
            )
            validation, test = (score_data(name, path.stat().st_mtime_ns)
                                for name, path in zip(("validation", "test"), score_files, strict=True))
            validation_rows = len(validation)
            test_rows, test_default_rate = len(test), test["target"].mean()
            ranking = benchmark_rankings(test, tuple(models))
        else:
            demo = demo_data(DEMO_PATH.stat().st_mtime_ns, registry)
            form = demo["form"]
            defaults = pd.Series(form["defaults"])
            numeric, choices, bounds = form["numeric"], form["choices"], form["bounds"]
            background = None
            validation_rows = demo["validation_rows"]
            test_rows, test_default_rate = demo["test_rows"], demo["test_default_rate"]
            ranking = demo["ranking"]
    except (OSError, ValueError, KeyError) as error:
        st.error("App inputs are unavailable. Extract the published models ZIP at the repository root. See app/README.md.")
        st.caption(str(error))
        return

    model_ids = sorted(models, key=lambda key: -models[key]["validation_roc_auc"])
    model_id = st.sidebar.selectbox("Prediction model", model_ids,
                                    index=model_ids.index(registry["default_model"]),
                                    format_func=lambda key: models[key]["label"], key="prediction_model")
    cohort = registry.get("validation_label", registry["validation_year"])
    transfer = models[model_id].get("threshold_transfer", False)
    calibration = models[model_id].get("calibration_method", "uncalibrated")
    fit_through = registry["validation_year"] if transfer else registry["fit_through_year"]
    st.sidebar.caption(f"Fit through {fit_through} · {calibration.title()} · validated on {cohort}")
    if not local_replay:
        st.sidebar.caption("Public demo · fitted models and published aggregate results")
    try:
        pipeline = load_model(models[model_id])
    except (OSError, ImportError, ValueError) as error:
        st.error(f"Could not load {models[model_id]['label']}. Regenerate the registry and model files.")
        st.caption(str(error))
        return

    predict, explain, cost, benchmark, insights, batch = st.tabs(TAB_NAMES)
    with cost:
        summary = model_policy(validation["target"], validation[model_id]) if local_replay else demo["validation"][model_id]
        threshold = threshold_tab(summary, validation_rows, model_id, cohort, transfer)
    with predict:
        row = prediction_tab(pipeline, threshold, defaults, numeric, choices, bounds)
        compare_offer(models, model_id, pipeline, row)
    with explain:
        explanation_tab(pipeline, model_id, row, background)
    with benchmark:
        benchmark_tab(models, ranking, registry["default_model"], test_rows, test_default_rate)
    with insights:
        insights_tab(models)
    with batch:
        batch_tab(pipeline, model_id, threshold, defaults, numeric, choices, bounds)


if __name__ == "__main__":
    main()
