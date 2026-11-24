"""Generate the final feature dictionary from the fitted column order."""

from pathlib import Path

from .features import get_feature_names

MEANINGS = {
    "loan_amnt": "Requested loan principal in dollars",
    "int_rate": "Quoted annual interest rate in percentage points",
    "home_ownership": "Reported housing tenure",
    "verification_status": "Lender status for verification of the primary applicant's income",
    "purpose": "Borrower-reported purpose of the loan",
    "zip_code": "Masked ZIP code prefix supplied with the application",
    "addr_state": "State supplied with the application",
    "dti": "Primary applicant's debt-to-income ratio",
    "delinq_2yrs": "Credit report delinquencies of at least 30 days in the prior two years",
    "inq_last_6mths": "Credit inquiries over the previous six months, excluding autos and mortgages",
    "mths_since_last_delinq": "Months since the last reported delinquency",
    "mths_since_last_record": "Months since the latest public record on file",
    "open_acc": "Number of open credit lines on the credit report",
    "pub_rec": "Count of derogatory public records",
    "revol_bal": "Outstanding balance across revolving accounts",
    "revol_util": "Percentage of available revolving credit in use",
    "total_acc": "Count of credit lines on file, including closed lines",
    "collections_12_mths_ex_med": "Nonmedical collections over the previous 12 months",
    "mths_since_last_major_derog": "Months since a delinquency of at least 90 days",
    "application_type": "Whether the application was individual or joint",
    "annual_inc_joint": "Reported combined annual income for joint applicants",
    "dti_joint": "Combined debt-to-income ratio for joint applicants",
    "verification_status_joint": "Lender status for verification of combined income",
    "acc_now_delinq": "Count of accounts delinquent at the credit snapshot",
    "tot_coll_amt": "Cumulative collection amounts on the applicant credit report",
    "tot_cur_bal": "Current balance summed across credit accounts",
    "open_acc_6m": "Credit accounts opened over the prior six months",
    "open_act_il": "Active installment accounts",
    "open_il_12m": "Installment accounts opened in the prior 12 months",
    "open_il_24m": "Installment accounts opened in the prior 24 months",
    "mths_since_rcnt_il": "Months since the most recent installment account opened",
    "total_bal_il": "Total current balance of installment accounts",
    "il_util": "Installment balance divided by the combined high-credit amount",
    "open_rv_12m": "Revolving accounts opened in the prior 12 months",
    "open_rv_24m": "Revolving accounts opened in the prior 24 months",
    "max_bal_bc": "Largest balance across bankcard accounts",
    "all_util": "Balance-to-limit utilization across trades",
    "total_rev_hi_lim": "Combined revolving high-credit limit",
    "inq_fi": "Personal finance inquiries",
    "total_cu_tl": "Number of finance trades",
    "inq_last_12m": "Credit inquiries over the previous 12 months",
    "acc_open_past_24mths": "Trades opened during the prior 24 months",
    "avg_cur_bal": "Average current balance across accounts",
    "bc_open_to_buy": "Available revolving capacity on bankcards",
    "bc_util": "Bankcard balances as a percentage of the combined bankcard limit",
    "chargeoff_within_12_mths": "Charge-offs on earlier credit accounts in the prior year",
    "mo_sin_old_il_acct": "Months since the oldest installment account opened",
    "mo_sin_old_rev_tl_op": "Months since the oldest revolving account opened",
    "mo_sin_rcnt_rev_tl_op": "Months since the latest revolving account opened",
    "mo_sin_rcnt_tl": "Months since the latest credit account opened",
    "mort_acc": "Count of mortgage accounts",
    "mths_since_recent_bc": "Months since the latest bankcard account opened",
    "mths_since_recent_bc_dlq": "Months since the latest bankcard delinquency",
    "mths_since_recent_inq": "Months since the latest credit inquiry",
    "mths_since_recent_revol_delinq": "Months since the latest revolving delinquency",
    "num_accts_ever_120_pd": "Accounts that reached 120 days past due",
    "num_actv_bc_tl": "Active bankcard trade count",
    "num_actv_rev_tl": "Active revolving trade count",
    "num_bc_sats": "Bankcard accounts in satisfactory standing",
    "num_bc_tl": "Total bankcard trades",
    "num_il_tl": "Total installment trades",
    "num_op_rev_tl": "Open revolving trades",
    "num_rev_accts": "Total revolving accounts",
    "num_rev_tl_bal_gt_0": "Revolving trades carrying a positive balance",
    "num_tl_120dpd_2m": "Accounts 120 days past due with a recent two-month update",
    "num_tl_30dpd": "Accounts 30 days past due with a recent two-month update",
    "num_tl_90g_dpd_24m": "Accounts at least 90 days past due during the prior 24 months",
    "num_tl_op_past_12m": "Trades opened in the prior year",
    "pct_tl_nvr_dlq": "Percent of trades with no recorded delinquency",
    "percent_bc_gt_75": "Percent of bankcard trades above 75% utilization",
    "pub_rec_bankruptcies": "Bankruptcies in the public record",
    "tax_liens": "Number of tax liens",
    "tot_hi_cred_lim": "Combined high-credit limits across credit accounts",
    "total_bal_ex_mort": "Total credit balance outside mortgages",
    "total_bc_limit": "Combined bankcard high-credit limit",
    "total_il_high_credit_limit": "Combined installment high-credit limit",
    "emp_length_years": "Reported years of employment",
    "term_months": "Repayment term in months",
    "credit_history_years": "Approximate years from earliest reported credit line to origination",
    "log_annual_inc": "Log-transformed primary applicant annual income",
    "fico_average": "Midpoint of the application FICO range",
    "risk_grade_ordinal": "Lender's ordered underwriting grade available at the quote stage",
}

ENGINEERED_TREATMENTS = {
    "emp_length_years": "Parse emp_length, using 0 for <1 year and 10 for 10+ years",
    "term_months": "Parse term as a month count",
    "credit_history_years": "Use issue_year minus earliest_cr_line calendar year",
    "log_annual_inc": "Take log1p of nonnegative annual_inc",
    "fico_average": "Average both fico_range_low and fico_range_high",
    "risk_grade_ordinal": "Use A1=0 through G5=34, with the grade midpoint if subgrade is unknown",
}


def write_data_dictionary(preprocessor, path: str | Path) -> None:
    """Write one row for each final matrix column, in matrix order."""
    rows = []
    for branch, transformer, columns in preprocessor.named_steps["encode"].transformers_:
        if branch == "numeric":
            for column in columns:
                engineered = ENGINEERED_TREATMENTS.get(column)
                treatment = "Training median if missing"
                if engineered:
                    treatment = f"{engineered}. {treatment}"
                rows.append((f"numeric__{column}", "Numeric", MEANINGS[column], treatment))
        elif branch == "missing":
            rows.extend(
                (f"missing__missingindicator_{column}", "Binary", f"Missing value for `{column}`",
                 "1 when missing before imputation. Added using the training missing rate")
                for column in columns
            )
        elif branch == "frequency":
            rows.extend(
                (f"frequency__{column}", "Numeric", MEANINGS[column],
                 "Training category share. Use 0 for an unseen category")
                for column in columns
            )
        elif branch == "categorical" and columns:
            onehot = transformer.named_steps["onehotencoder"]
            names = iter(onehot.get_feature_names_out(columns))
            for column, categories in zip(columns, onehot.categories_):
                rows.extend(
                    (f"categorical__{next(names)}", "Binary", f"{MEANINGS[column]} equals `{level}`",
                     "One-hot after Unknown fill. Unseen levels produce an all-zero block")
                    for level in categories
                )

    names = get_feature_names(preprocessor)
    if names != [row[0] for row in rows]:
        raise ValueError("Dictionary rows must match the transformed feature order.")
    lines = [
        "# Model feature dictionary",
        "",
        f"Generated by `notebooks/02_preprocessing.ipynb` for the {len(names)} fitted output columns.",
        "Both pipelines use this order and output float32 matrices. The linear builder standardizes",
        "the numeric branch using training statistics. Binary flags and frequency codes stay unscaled.",
        "Issue year is an input to credit-age calculation. The target is passed separately.",
        "",
        "| Feature | Type | Meaning | Treatment |",
        "| --- | --- | --- | --- |",
        *(f"| `{name}` | {kind} | {meaning} | {treatment} |" for name, kind, meaning, treatment in rows),
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
