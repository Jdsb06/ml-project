# Local Streamlit demo

From the repository root, activate the Python environment and install `requirements.txt`. Use the main README to create the processed LendingClub splits if they are missing. Train the nine pipelines once, then start Streamlit.

```bash
python -m src.train --jobs 2
streamlit run app/app.py
```

Open the local URL printed by Streamlit. The training command creates `models/app_model_registry.json`, the fitted pipeline files, and the validation and test score files in `results/`. Keep those files from the same run. The default model is selected by 2016 validation ROC-AUC.

```bash
streamlit run app/app.py --server.headless=true
python -m pytest -q tests/test_app_smoke.py
```

Run the smoke tests in a separate terminal while the server is running, or run them independently. The tests check raw-row predictions against direct `predict_proba`, check saved test scores for all registered models, and exercise the Streamlit form, threshold controls, and batch download.

## Use the app

- **Predict** scores the offer with the model selected in the sidebar. Loan fields start at the training cohort’s medians or modes. The form’s FICO value supplies the score used in both original endpoints, and a selected grade without a subgrade uses the pipeline’s grade midpoint. Risk bands are demo labels. The lending action follows the selected default-probability threshold.
- **Explain** computes an individual SHAP waterfall on request. Contributions are approximate and depend on the eight training reference loans and the encoded feature representation. PCA remains part of the explained prediction function.
- **Cost & Threshold** estimates cost on 2016 validation. Change the error-cost ratio to retune the optimum, or clear the checkbox to pick a manual threshold. Predict and Batch use the same active threshold.
- **Benchmark** shows the recorded out-of-time test metrics, fit and inference times, and ROC and precision–recall curves through the shared evaluator.
- **Data Insights** shows saved EDA figures and cumulative explained variance from the fitted PCA pipeline.
- **Batch** accepts up to 10,000 rows. Download the example CSV for column names. Use percent values in percentage points and supply either `fico` or both `fico_range_low` and `fico_range_high`. Missing fields use training defaults where available. Score the CSV and download the original records with the three prediction columns appended.

The demo uses historical accepted loans with resolved outcomes. Rate and grade are offer-stage inputs, scores have no separate calibration pass, and standardized training defaults may differ from an individual applicant’s true profile.

## Capture screenshots

At 100% browser zoom, keep the sidebar visible so the selected model is identifiable. Capture these views with the app output visible.

1. **Predict.** Keep the default model and click **Score loan**. Include the form, probability, risk band, and decision.
2. **Explain.** Keep the same loan, click **Calculate SHAP**, and wait for the waterfall.
3. **Cost & Threshold.** Set the ratio to **10:1** and leave **Use validation-optimal threshold for predictions** checked. Capture the minimum, markers, and curve.
4. **Benchmark and Data Insights.** Capture the metrics table and ROC/PR plots. In a separate image, capture an EDA figure and the PCA chart.
5. **Batch.** Download and re-upload the example CSV, then click **Score CSV**. Include the completed preview and **Download predictions** button.
