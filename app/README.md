# Local Streamlit demo

From the repository root, activate the Python environment and install `requirements.txt`. See [Getting the models](../README.md#getting-the-models) for the fitted artifacts and the expected locations of the local training split and score tables. With only the public model ZIP, follow the [public app replay](../README.md#public-app-replay) to generate the local split and benchmark predictions. With local predictions generated, publish the score tables and app registry before starting Streamlit.

```bash
python -m src.train --jobs 2
streamlit run app/app.py
```

Open the local URL printed by Streamlit. The publication command verifies the file hashes and cohort alignment, then creates `models/app_model_registry.json` and the validation and test score files in `results/`. The app points to the exact fitted benchmark files. The default is the benchmark's development-selected artifact.

```bash
streamlit run app/app.py --server.headless=true
python -m pytest -q tests/test_app_smoke.py
```

Run the smoke tests in a separate terminal while the server is running, or run them independently. The tests check raw-row predictions against direct `predict_proba`, check saved test scores for all registered models, and exercise the Streamlit form, threshold controls, and batch download.

## Use the app

- **Predict** scores the offer with the model selected in the sidebar. Loan fields start at the training cohort’s medians or modes. The form’s FICO value supplies both endpoints, and a grade without a subgrade uses the pipeline’s grade midpoint. Enable **Compare scores for this offer** to see two predictions and their calibration methods on the same row. The lending action follows the active threshold for the selected model.
- **Explain** computes a grouped Shapley waterfall in probability units using eight training reference loans. PCA and calibration remain part of the prediction function.
- **Cost & Threshold** estimates cost on July–December 2016 validation. For models subsequently refitted through 2016, the app labels cutoffs transferred from the matching through-2015 fit. Change the ratio to recompute the optimum or select a manual threshold. Predict and Batch use the active threshold.
- **Benchmark** shows the recorded out-of-time test metrics, fit and inference times, and ROC and precision–recall curves through the shared evaluator.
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
