"""Recover chronological metadata without changing established predictor files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PERCENT_COLUMNS, TARGET_MAP, TEXT_COLUMNS, _excluded

ROOT = Path(__file__).resolve().parents[1]


def row_hashes(frame):
    return pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype=np.uint64)


def recover_months(raw, data_dir=ROOT / "data/processed"):
    data_dir = Path(data_dir)
    sample = pd.read_parquet(data_dir / "sample.parquet")
    sample = sample.loc[sample.issue_year.eq(2016)]
    expected = row_hashes(sample)
    if len(np.unique(expected)) != len(expected):
        raise ValueError("Duplicate sample row hashes prevent unambiguous month recovery.")
    wanted = set(map(int, expected))
    found = {}
    with pd.read_csv(raw, usecols=lambda c: not _excluded(c),
                     dtype={c: "object" for c in TEXT_COLUMNS + PERCENT_COLUMNS},
                     chunksize=50_000, low_memory=False) as chunks:
        for chunk in chunks:
            months = pd.to_datetime(chunk.issue_d.str.strip(), format="%b-%Y", errors="coerce")
            target = chunk.loan_status.str.strip().map(TARGET_MAP)
            keep = months.dt.year.eq(2016) & target.notna()
            if not keep.any():
                continue
            clean = chunk.loc[keep].drop(columns=["issue_d", "loan_status"]).copy()
            clean["target"] = target.loc[keep].astype("int8")
            clean["issue_year"] = months.loc[keep].dt.year.astype("int16")
            for c in PERCENT_COLUMNS:
                if c in clean:
                    clean[c] = pd.to_numeric(clean[c].str.strip().str.rstrip("%"), errors="raise")
            clean = clean[sample.columns].astype(sample.dtypes.to_dict())
            for h, month in zip(row_hashes(clean), months.loc[keep].dt.month):
                key = int(h)
                if key in wanted:
                    if key in found and found[key] != int(month):
                        raise ValueError("Ambiguous month for a sampled loan.")
                    found[key] = int(month)
            print(f"Recovered months: {len(found):,}/{len(wanted):,}", flush=True)
    if wanted != set(found):
        raise ValueError(f"Month recovery incomplete: {len(wanted - set(found))} unmatched rows.")
    result = pd.DataFrame({"row_hash": expected, "issue_month": [found[int(h)] for h in expected]})
    path = data_dir / "issue_months.parquet"
    result.to_parquet(path, index=False)
    print(f"Saved {len(result):,} exact matched issue months to {path}")


def development_partitions(train, months):
    hashes = row_hashes(train)
    if len(np.unique(hashes)) != len(hashes):
        raise ValueError("Training records must have unique stable hashes.")
    mapping = months.set_index("row_hash").issue_month
    month = pd.Series(hashes, index=train.index).map(mapping)
    if month.loc[train.issue_year.eq(2016)].isna().any():
        raise ValueError("Missing 2016 issue-month metadata; run src.temporal first.")
    masks = {
        "fit": train.issue_year.le(2014),
        "validation": train.issue_year.eq(2015),
        "calibration": train.issue_year.eq(2016) & month.le(6),
        "selection": train.issue_year.eq(2016) & month.ge(7),
    }
    membership = np.column_stack([mask.to_numpy() for mask in masks.values()])
    if not (membership.sum(axis=1) == 1).all():
        raise ValueError("Development partitions must cover training rows exactly once.")
    parts = {name: train.loc[mask].copy() for name, mask in masks.items()}
    if any(set(frame.target.unique()) != {0, 1} for frame in parts.values()):
        raise ValueError("Every development partition must contain both classes.")
    return parts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    recover_months(args.raw, args.data_dir)
