"""Build a reproducible, time-split sample of resolved LendingClub loans."""

import argparse
import hashlib
import json
import os
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from .evaluate import append_metrics, evaluate, roc_auc
from .features import build_preprocessor

SEED = 42
DEFAULT_SAMPLE_SIZE = 250_000
MIN_FEATURES = 50
TARGET_MAP = {"Fully Paid": 0, "Charged Off": 1, "Default": 1}
LEAK_COLUMNS = {
    "total_pymnt", "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee", "last_pymnt_d",
    "last_pymnt_amnt", "next_pymnt_d", "out_prncp", "out_prncp_inv",
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "debt_settlement_flag", "debt_settlement_flag_date", "deferral_term",
    "payment_plan_start_date", "orig_projected_additional_accrued_interest",
    "pymnt_plan",
}
LEAK_PREFIXES = ("hardship_", "settlement_")
IDENTIFIER_COLUMNS = {"id", "member_id", "url", "desc", "title", "emp_title"}
METADATA_COLUMNS = ["target", "issue_year"]

# Keep these fields categorical even in CSV chunks where every entry is missing.
TEXT_COLUMNS = (
    "loan_status", "issue_d", "term", "grade", "sub_grade", "emp_length",
    "home_ownership", "verification_status", "purpose", "zip_code", "addr_state",
    "earliest_cr_line", "initial_list_status", "application_type",
    "verification_status_joint", "sec_app_earliest_cr_line", "disbursement_method",
)
PERCENT_COLUMNS = ("int_rate", "revol_util", "sec_app_revol_util")
ISSUE_MONTH = "issue_month"
CACHE_VERSION = 1
CACHE_METADATA = b"morpheus_resolved_source"


def raw_csv_path(root: Path = Path(".")) -> Path:
    """Find the configured raw input or the conventional local CSV/GZIP path."""
    configured = os.environ.get("LENDINGCLUB_RAW_PATH")
    if configured:
        return root / Path(configured).expanduser()
    plain = root / "data/raw/accepted_2007_to_2018Q4.csv"
    compressed = plain.with_suffix(".csv.gz")
    return compressed if compressed.is_file() else plain


def _excluded(column: str) -> bool:
    return (
        column in LEAK_COLUMNS
        or column in IDENTIFIER_COLUMNS
        or column.startswith(LEAK_PREFIXES)
    )


def _resolved_batches(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw CSV missing at {path}. See README.md for the Kaggle and Drive setup steps."
        )

    columns = pd.read_csv(path, nrows=0).columns
    missing = {"loan_status", "issue_d"}.difference(columns)
    if missing:
        raise ValueError(f"Raw CSV is missing required columns: {', '.join(sorted(missing))}")

    with pd.read_csv(
        path,
        usecols=lambda name: not _excluded(name),
        dtype={name: "object" for name in TEXT_COLUMNS + PERCENT_COLUMNS},
        chunksize=50_000,
        low_memory=False,
    ) as reader:
        for chunk in reader:
            status = chunk["loan_status"].str.strip()
            target = status.map(TARGET_MAP).dropna()
            if target.empty:
                continue
            resolved = chunk.loc[target.index].copy()
            issue_month = pd.to_datetime(
                resolved.pop("issue_d").str.strip(), format="%b-%Y", errors="coerce"
            )
            if issue_month.isna().any():
                raise ValueError("A resolved loan has a missing or invalid issue_d (expected Mon-YYYY).")
            resolved.drop(columns="loan_status", inplace=True)
            resolved["target"] = target.astype("int8")
            resolved["issue_year"] = issue_month.dt.year.astype("int16")
            for column in PERCENT_COLUMNS:
                if column in resolved:
                    values = resolved[column].str.strip().str.rstrip("%")
                    resolved[column] = pd.to_numeric(values, errors="raise").astype("float64")
            yield resolved, issue_month.dt.month.astype("int8")


def load_raw(path: str | Path) -> pd.DataFrame:
    """Return all resolved loans as a DataFrame for callers that need the entire pool."""
    chunks = [frame for frame, _ in _resolved_batches(path)]

    if not chunks:
        raise ValueError("The CSV contains no Fully Paid, Charged Off, or Default loans.")
    return pd.concat(chunks, ignore_index=True)


def row_hashes(frame):
    return pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)


def _source_identity(path: Path) -> dict:
    stat = path.stat()
    return {
        "version": CACHE_VERSION, "path": str(path.resolve()),
        "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_resolved_cache(raw: Path, cache: Path, identity: dict) -> None:
    batches = _resolved_batches(raw)
    first = next(batches, None)
    if first is None:
        raise ValueError("The CSV contains no Fully Paid, Charged Off, or Default loans.")

    strings = set(TEXT_COLUMNS)
    metadata_types = {"target": pa.int8(), "issue_year": pa.int16(), ISSUE_MONTH: pa.int8()}
    schema = pa.schema([
        (name, pa.string() if name in strings else metadata_types.get(name, pa.float64()))
        for name in [*first[0].columns, ISSUE_MONTH]
    ])
    integer_columns = set(first[0].select_dtypes(include="int64"))
    with TemporaryDirectory(prefix="resolved-", dir=cache.parent) as staging:
        temporary = Path(staging) / cache.name
        with pq.ParquetWriter(temporary, schema) as writer:
            for frame, months in chain((first,), batches):
                integer_columns.intersection_update(frame.select_dtypes(include="int64").columns)
                frame[ISSUE_MONTH] = months
                writer.write_table(pa.Table.from_pandas(frame, schema=schema, preserve_index=False))
            digest = _file_sha256(raw)
            if _source_identity(raw) != identity:
                raise ValueError("The raw file changed while the resolved cache was being built.")
            writer.add_key_value_metadata({CACHE_METADATA: json.dumps({
                **identity, "sha256": digest, "integer_columns": sorted(integer_columns),
            })})
        temporary.replace(cache)


def _sample_cached(raw: Path, cache_dir: Path, n: int):
    identity = _source_identity(raw)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = cache_dir / f"resolved-{cache_key}.parquet"
    if path.is_file():
        print(f"Using resolved cache: {path}", flush=True)
    else:
        print(f"Building resolved cache: {path}", flush=True)
        _write_resolved_cache(raw, path, identity)

    with pq.ParquetFile(path) as parquet:
        source = json.loads(parquet.metadata.metadata[CACHE_METADATA])
        strata = parquet.read(columns=METADATA_COLUMNS).to_pandas()
        counts = strata.groupby(METADATA_COLUMNS).size().rename("rows").reset_index()
        positions = make_sample(strata.assign(position=strata.index), n).position.to_numpy()
        sorted_positions = np.sort(positions)
        pieces = []
        offset = 0
        for batch in parquet.iter_batches(batch_size=50_000):
            end = offset + batch.num_rows
            start_i, end_i = np.searchsorted(sorted_positions, [offset, end])
            if end_i > start_i:
                pieces.append(batch.take(sorted_positions[start_i:end_i] - offset).to_pandas())
            offset = end
    sample = pd.concat(pieces, ignore_index=True).iloc[np.searchsorted(sorted_positions, positions)]
    sample = sample.reset_index(drop=True).astype(dict.fromkeys(source["integer_columns"], "int64"))
    return sample, counts, source


def make_sample(df: pd.DataFrame, n: int = DEFAULT_SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Draw exactly min(n, len(df)) rows in proportion to target-by-year counts."""
    if n <= 0:
        raise ValueError("Sample size must be positive.")
    if n >= len(df):
        return df.reset_index(drop=True)
    if df[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Target and issue year must be present for every sampled row.")

    groups = df.groupby(METADATA_COLUMNS, sort=True, observed=True)
    scaled_counts = groups.size() * n
    quotas = scaled_counts // len(df)
    # Assign leftover rows to the largest fractional quotas. Sorted strata break ties.
    leftover = n - quotas.sum()
    remainders = (scaled_counts % len(df)).sort_values(ascending=False, kind="stable")
    quotas.loc[remainders.index[:leftover]] += 1

    rng = np.random.RandomState(seed)
    parts = [group.sample(n=int(quotas.at[key]), random_state=rng) for key, group in groups]
    sample = pd.concat(parts, ignore_index=True)
    return sample.sample(frac=1, random_state=rng, ignore_index=True)


def time_split(df: pd.DataFrame, cutoff_year: int = 2016) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return all rows through the cutoff year, then rows from later years."""
    years = df["issue_year"]
    if years.isna().any():
        raise ValueError("Issue year is required for a time split.")
    return df.loc[years <= cutoff_year].copy(), df.loc[years > cutoff_year].copy()


def stratified_split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fallback split that stratifies on the binary target."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df["target"])


def _write_missingness_notes(sample_features: pd.DataFrame, path: Path) -> None:
    missing = sample_features.isna().mean().sort_values(ascending=False, kind="stable").head(20)
    lines = [
        "# Sample missingness",
        "",
        f"Generated from {len(sample_features):,} sampled loans by `python -m src.data`.",
        "",
        "| Feature | Missing |",
        "| --- | ---: |",
    ]
    lines.extend(f"| `{column}` | {fraction:.2%} |" for column, fraction in missing.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_baseline(train: pd.DataFrame, test: pd.DataFrame) -> None:
    X_train = train.drop(columns=METADATA_COLUMNS)
    X_test = test.drop(columns=METADATA_COLUMNS)
    baseline = make_pipeline(
        build_preprocessor(X_train, scale=True),
        LogisticRegression(max_iter=1000, random_state=SEED),
    )
    started = perf_counter()
    baseline.fit(X_train, train["target"])
    train_seconds = perf_counter() - started
    started = perf_counter()
    probabilities = baseline.predict_proba(X_test)[:, 1]
    inference_seconds = perf_counter() - started

    metrics = evaluate(test["target"], probabilities)
    append_metrics("checkpoint1_logistic", metrics, train_seconds, inference_seconds)
    print(f"Logistic regression test ROC-AUC: {metrics['roc_auc']:.4f}")
    if metrics["roc_auc"] > 0.85:
        print("Possible leakage. Audit when each influential feature became available.")
        # Check marginal separation without fitting a second model.
        scores = {}
        for column in X_test.select_dtypes(include="number"):
            observed = X_test[column].notna()
            target = test.loc[observed, "target"]
            if target.nunique() == 2:
                auc = roc_auc(target, X_test.loc[observed, column])
                scores[column] = max(auc, 1 - auc)
        for column in sorted(scores, key=scores.get, reverse=True)[:5]:
            print(f"  {column}: direction-adjusted single-feature ROC-AUC {scores[column]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=raw_csv_path(),
                        help="Accepted loans CSV or CSV.GZ (or set LENDINGCLUB_RAW_PATH)")
    parser.add_argument("--cache-dir", type=Path, default=os.environ.get("LENDINGCLUB_CACHE_DIR"),
                        help="Persist the resolved Parquet (or set LENDINGCLUB_CACHE_DIR)")
    parser.add_argument("--out", type=Path, required=True, help="Path for the sample parquet")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--missingness-notes", type=Path, default=Path("docs/MISSINGNESS_NOTES.md"))
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Prepare data only; leave test prediction to the benchmark notebook")
    args = parser.parse_args()
    if args.out.name in {"train.parquet", "test.parquet", "issue_months.parquet", "dataset_manifest.json"}:
        parser.error("--out must not use a filename reserved for another data preparation output")

    try:
        if args.cache_dir is None:
            with TemporaryDirectory(prefix="morpheus-data-") as temporary:
                sample, full_counts, source = _sample_cached(args.raw, Path(temporary), args.sample_size)
        else:
            sample, full_counts, source = _sample_cached(args.raw, args.cache_dir, args.sample_size)
        full_rows = int(full_counts["rows"].sum())
        full_rate = full_counts.loc[full_counts.target.eq(1), "rows"].sum() / full_rows
        months = sample.pop(ISSUE_MONTH)
        train, test = time_split(sample)
        features = sample.columns.drop(METADATA_COLUMNS)
        excluded = [column for column in features if _excluded(column) or column == "loan_status"]
        if excluded:
            raise ValueError(f"Excluded columns remain: {', '.join(excluded)}")
        if len(features) < MIN_FEATURES:
            raise ValueError(f"Only {len(features)} predictors remain. At least {MIN_FEATURES} are required.")
        if train["target"].nunique() != 2 or test["target"].nunique() != 2:
            raise ValueError("The time split must have both outcome classes in train and test.")
    except (FileNotFoundError, ValueError) as error:
        parser.exit(status=1, message=f"{error}\n")

    print(f"Resolved loans: {full_rows:,} | default rate: {full_rate:.2%}")
    print(f"Sample: {len(sample):,} | default rate: {sample['target'].mean():.2%}")
    print(f"Train (<= 2016): {len(train):,} | default rate: {train['target'].mean():.2%}")
    print(f"Test (> 2016): {len(test):,} | default rate: {test['target'].mean():.2%}")
    print(f"Remaining predictors: {len(features)} | excluded columns remaining: {len(excluded)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.out, index=False)
    train.to_parquet(args.out.with_name("train.parquet"), index=False)
    test.to_parquet(args.out.with_name("test.parquet"), index=False)
    in_2016 = sample.issue_year.eq(2016)
    month_metadata = pd.DataFrame({
        "row_hash": row_hashes(sample.loc[in_2016]),
        ISSUE_MONTH: months.loc[in_2016].to_numpy(),
    })
    month_metadata.to_parquet(args.out.with_name("issue_months.parquet"), index=False)
    _write_missingness_notes(sample[features], args.missingness_notes)
    manifest = {
        "raw_path": args.raw.name, "raw_sha256": source["sha256"],
        "raw_bytes": source["bytes"], "seed": SEED,
        "requested_sample_rows": args.sample_size, "resolved_rows": full_rows,
        "resolved_default_rate": float(full_rate), "predictors": len(features),
        "excluded_columns_remaining": excluded,
        "partitions": {
            name: {"rows": len(frame), "default_rate": float(frame.target.mean()),
                   "first_year": int(frame.issue_year.min()), "last_year": int(frame.issue_year.max())}
            for name, frame in (("sample", sample), ("train", train), ("test", test))
        },
        "resolved_counts_by_target_and_year": full_counts.to_dict("records"),
        "sample_counts_by_target_and_year": sample.groupby(METADATA_COLUMNS).size().rename("rows").reset_index().to_dict("records"),
        "skip_checkpoint1_baseline": args.skip_baseline,
    }
    args.out.with_name("dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.skip_baseline:
        _run_baseline(train, test)


if __name__ == "__main__":
    main()
