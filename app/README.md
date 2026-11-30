# Local Streamlit demo

## Public demo

Follow the [quick start](../README.md#quick-start) to install dependencies and extract the original fitted model ZIP, then open the URL printed by Streamlit.

```bash
python -m streamlit run app/app.py --server.headless true
python -m pytest -q tests/test_app_smoke.py
```

The app scores with the published fitted pipelines. The [aggregate demo inputs](demo_inputs.json.gz) record training medians, modes, form ranges and categories, validation error counts at each manual slider threshold, exact validation optima for integer ratios 1:1 through 20:1, and sampled ROC and precision–recall coordinates. The app checks that the aggregate inputs match the current registry's fitted model hashes. Reports and tables use the full cohorts. The public explanation uses a synthetic reference offer assembled from training medians and modes.

## Research replay

Follow the [research replay](../README.md#research-mode-app-replay) to generate the processed split and score tables. The publication command verifies hashes and cohort alignment and writes the app registry and score files. The app uses the local training split and both score tables when all three are present. This mode uses eight training reference loans for explanations. Rebuild the public aggregate inputs from a verified replay with `python scripts/build_app_demo.py`.

## Use the app

- **Predict** scores the offer with the model selected in the sidebar. Loan fields start at the training cohort’s medians or modes. The form’s FICO value supplies both endpoints, and a grade without a subgrade uses the pipeline’s grade midpoint. Enable **Compare scores for this offer** to see two predictions and their calibration methods on the same row. The lending action follows the active threshold for the selected model. Editing an input clears the prior score and explanation until you score the new offer.
- **Explain** computes a grouped Shapley waterfall in probability units and labels its reference. PCA and calibration remain part of the prediction function.
- **Cost & Threshold** estimates cost on July–December 2016 validation. For models subsequently refitted through 2016, the app labels cutoffs transferred from the matching through-2015 fit. Change the ratio to recompute the optimum or select a manual threshold. Predict and Batch use the active threshold.
- **Benchmark** shows the recorded out-of-time test metrics and fit and inference times for every artifact. Select which models to plot on the ROC and precision–recall charts.
- **Data Insights** shows saved EDA figures and cumulative explained variance from the fitted PCA pipeline.
- **Batch** accepts up to 10,000 rows. Download the example CSV for column names. Use percent values in percentage points and supply either `fico` or both `fico_range_low` and `fico_range_high`. Missing fields use training defaults where available. Score the CSV and download the original records with the three prediction columns appended.

The demo uses historical accepted loans with resolved outcomes. Rate and grade are offer-stage inputs. The sidebar identifies the selected model's calibration, and the form and batch scorer check loan amounts and debt-to-income ratios against the observed reference-cohort ranges.

## Capture screenshots

At 100% browser zoom, keep the sidebar visible so the selected model is identifiable. Capture these views with the app output visible.

1. **Predict.** Keep the default model and click **Score loan**. Include the form, probability, risk band, and decision.
2. **Explain.** Keep the same loan, click **Calculate SHAP**, and wait for the waterfall.
3. **Cost & Threshold.** Set the ratio to **10:1** and leave **Use validation-optimal threshold for predictions** checked. Capture the minimum, markers, and curve.
4. **Benchmark and Data Insights.** Capture the metrics table and ROC/PR plots. In a separate image, capture an EDA figure and the PCA chart.
5. **Batch.** Download and re-upload the example CSV, then click **Score CSV**. Include the completed preview and **Download predictions** button.
