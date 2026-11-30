"""Export aggregate app evidence from a verified research replay."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.demo import DEMO_PATH, summarize_demo
from app.utils import read_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT, help="Checkout with published app scores and train split")
    parser.add_argument("--out", type=Path, default=DEMO_PATH)
    args = parser.parse_args()
    registry = read_registry(args.source)
    train = pd.read_parquet(args.source / "data/processed/train.parquet")
    fit = train.loc[train["issue_year"].le(registry["fit_through_year"])]
    validation, test = (pd.read_parquet(args.source / "results" / f"{name}_scores.parquet")
                        for name in ("validation", "test"))
    demo = summarize_demo(registry, fit, validation, test)
    contents = json.dumps(demo, separators=(",", ":"), allow_nan=False).encode()
    args.out.write_bytes(gzip.compress(contents, mtime=0))


if __name__ == "__main__":
    main()
