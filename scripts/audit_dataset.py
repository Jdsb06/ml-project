"""Measure sample representativeness and timing constraints without exporting loan rows."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audit import single_feature_auc
from src.data import METADATA_COLUMNS, TARGET_MAP, _excluded, raw_csv_path
from src.feature_dictionary import MEANINGS
from src.features import PREPROCESSING_EXCLUSIONS, REPLACED_FIELDS, get_feature_names, tree_preprocessor

APPLICATION_FIELDS = {
    "loan_amnt", "emp_length", "home_ownership", "annual_inc", "purpose", "zip_code", "addr_state",
    "dti", "application_type", "annual_inc_joint", "dti_joint",
}
OFFER_FIELDS = {"term", "int_rate", "grade", "sub_grade", "verification_status", "verification_status_joint"}


def inspect_source(path):
    columns = ["id", "member_id", "loan_status", "issue_d", "last_pymnt_d", "term"]
    present = pd.read_csv(path, nrows=0).columns
    loan_ids = set()
    rows = resolved_rows = resolved_with_id = resolved_with_borrower_id = 0
    boundaries = {2015: [0, 0], 2016: [0, 0], 2017: [0, 0]}
    statuses = pd.Series(dtype="int64")
    strata = pd.MultiIndex.from_arrays([[], [], []], names=["issue_year", "term_months", "outcome"])
    resolution_by_term = pd.Series(index=strata, dtype="int64")
    for frame in pd.read_csv(path, usecols=columns, dtype=str, chunksize=200_000):
        rows += len(frame)
        status = frame.loan_status.str.strip()
        statuses = statuses.add(status.value_counts(), fill_value=0)
        term = frame.term.str.strip().map({"36 months": 36, "60 months": 60})
        year = pd.to_datetime(frame.issue_d, format="%b-%Y", errors="coerce").dt.year
        outcome = status.map(TARGET_MAP).map({0: "fully_paid", 1: "default"})
        in_scope = status.isin(TARGET_MAP) | status.isin({
            "Current", "Late (16-30 days)", "Late (31-120 days)", "In Grace Period", "Issued",
        })
        by_term = pd.DataFrame({"issue_year": year, "term_months": term, "outcome": outcome.fillna("open")})
        counts = by_term.loc[in_scope].value_counts()
        resolution_by_term = resolution_by_term.add(counts, fill_value=0)
        resolved = frame.loc[status.isin(TARGET_MAP)]
        resolved_rows += len(resolved)
        ids = resolved.id.dropna()
        resolved_with_id += len(ids)
        loan_ids.update(ids)
        resolved_with_borrower_id += int(resolved.member_id.notna().sum())
        paid = resolved.loc[status.eq("Fully Paid")]
        issued = year.loc[paid.index]
        last_paid = pd.to_datetime(paid.last_pymnt_d, format="%b-%Y", errors="coerce").dt.year
        for boundary, counts in boundaries.items():
            before = issued.lt(boundary)
            counts[0] += int(before.sum())
            counts[1] += int((before & last_paid.ge(boundary)).sum())
    resolution = (resolution_by_term.unstack(fill_value=0).reindex(columns=["fully_paid", "default", "open"], fill_value=0)
                  .sort_index().astype(int).reset_index())
    resolution[["issue_year", "term_months"]] = resolution[["issue_year", "term_months"]].astype(int)
    resolution = resolution.rename(columns={"default": "resolved_default", "fully_paid": "resolved_paid"})
    return {
        "source_rows": rows, "source_fields": len(present), "resolved_rows": resolved_rows,
        "resolved_with_loan_id": resolved_with_id, "distinct_resolved_loan_ids": len(loan_ids),
        "resolved_with_borrower_id": resolved_with_borrower_id,
        "loan_status_counts": statuses.astype(int).to_dict(),
        "status_by_issue_year_and_term": resolution.to_dict("records"),
        "eventual_paid_outcomes_and_last_payment_at_or_after_boundary": {
            boundary: {"eventual_fully_paid": counts[0], "last_payment_in_or_after_boundary_year": counts[1]}
            for boundary, counts in boundaries.items()
        },
    }


def compare_sample(sample, cache):
    categories = ("grade", "term", "purpose", "target", "issue_year")
    numeric = ("loan_amnt", "int_rate", "annual_inc", "dti")
    pool = pd.read_parquet(cache, columns=[*categories, *numeric])
    checks = []
    for column in categories:
        full = pool[column].fillna("<missing>").value_counts(normalize=True)
        selected = sample[column].fillna("<missing>").value_counts(normalize=True)
        gap = full.sub(selected, fill_value=0).abs()
        checks.append({"feature": column, "distance": "total variation", "value": gap.sum() / 2})
    for column in numeric:
        distance = ks_2samp(pool[column].dropna(), sample[column].dropna()).statistic
        checks.append({"feature": column, "distance": "KS statistic", "value": distance})
    return pd.DataFrame(checks)


def feature_availability(columns, offer_engineer, full_engineer):
    rows = []
    for name in columns:
        if name in PREPROCESSING_EXCLUSIONS:
            availability = "Excluded from the model"
        elif name in APPLICATION_FIELDS:
            availability = "Application field"
        elif name in OFFER_FIELDS:
            availability = "Lender offer or verification field"
        elif name == "policy_code":
            availability = "Administrative field, no training variation"
        else:
            availability = "Underwriting credit snapshot assumed; no field timestamp in archive"
        rows.append({
            "raw_field": name, "availability": availability,
            "description": MEANINGS.get(name, REPLACED_FIELDS.get(name, PREPROCESSING_EXCLUSIONS.get(name, ""))),
            "through_2015_fit": offer_engineer.dropped_columns_.get(name, REPLACED_FIELDS.get(name, "Retained")),
            "through_2016_refit": full_engineer.dropped_columns_.get(name, REPLACED_FIELDS.get(name, "Retained")),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=raw_csv_path(ROOT))
    parser.add_argument("--resolved", type=Path, required=True, help="Resolved cache Parquet from src.data")
    parser.add_argument("--out", type=Path, default=ROOT / "results/audit")
    args = parser.parse_args()
    data_dir = ROOT / "data/processed"
    sample, train, test = [pd.read_parquet(data_dir / f"{name}.parquet") for name in ("sample", "train", "test")]
    fit = train.loc[train.issue_year.lt(2016)]
    validation = train.loc[train.issue_year.eq(2016)]
    raw_fit, raw_val = (frame.drop(columns=METADATA_COLUMNS) for frame in (fit, validation))
    auc = single_feature_auc(raw_val, validation.target, X_train=raw_fit, y_train=fit.target)
    processor = tree_preprocessor().fit(fit.drop(columns="target"))
    engineering = processor.steps[0][1]
    full_engineering = tree_preprocessor().steps[0][1].fit(train.drop(columns="target"))
    summary = inspect_source(args.raw)
    summary.update({
        "raw_predictors": len(raw_fit.columns),
        "encoded_predictors_through_2015": len(get_feature_names(processor)),
        "leakage_exclusions_present": [column for column in raw_fit if _excluded(column)],
        "preprocessing_drops_through_2015": engineering.dropped_columns_,
        "largest_training_issue_year": int(train.issue_year.max()),
        "smallest_test_issue_year": int(test.issue_year.min()),
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dataset_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    auc.to_csv(args.out / "univariate_auc_2016.csv")
    feature_availability(raw_fit.columns, engineering, full_engineering).to_csv(
        args.out / "feature_availability.csv", index=False,
    )
    compare_sample(sample, args.resolved).to_csv(args.out / "sample_distances.csv", index=False)


if __name__ == "__main__":
    main()
