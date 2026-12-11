#!/usr/bin/env python
"""Examples of different votes under identical recorded conditions (Table S2 of the article).

Lists the groups of ASHRAE-2022 votes whose 12 baseline features are identical
(the "Case B" groups of the nearest-neighbour analysis, experiment E9b of the
published code: numerical variables rounded to 3 decimals, categorical variables
after the category normalisation) and prints the groups whose votes differ.

It reuses the loader and the feature list of ``analysis/nn_cases.py``, so the
groups are those counted in ``table_nn_disagreement`` (22 groups, 47 votes).
Nothing is fitted.

Usage (from the repository root):
    python analysis/twin_vote_examples.py [--out twins.csv]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

TARGETS = ["thermal_sensation", "TSV_3p", "thermal_preference"]
ROUND_DECIMALS = 3  # analysis/nn_cases.py ROUND_DECIMALS


def twin_groups(code_dir: Path) -> pd.DataFrame:
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(code_dir / "analysis"))
    import nn_cases  # E9b

    numerical, categorical = nn_cases.feature_set(nn_cases.FROZEN_FEATURES_KEY)
    features = numerical + categorical
    df, _ = nn_cases.load_cohort(code_dir / "Data" / "ASHRAE_2022_Clean_api.csv",
                                 numerical, categorical, TARGETS)
    key = df[features].copy()
    for col in features:
        if pd.api.types.is_numeric_dtype(key[col]):
            key[col] = key[col].round(ROUND_DECIMALS)
        else:
            key[col] = key[col].astype(str).str.strip()
    df["group"] = key.apply(lambda r: tuple(r.values), axis=1)
    sizes = df.groupby("group")["row_idx"].transform("size")
    twins = df[sizes >= 2].copy()
    twins["group_id"] = twins.groupby("group", sort=True).ngroup()
    for t in TARGETS:
        twins[f"differs_{t}"] = twins.groupby("group_id")[t].transform("nunique") > 1
    cols = ["group_id", "row_idx"] + features + TARGETS + [f"differs_{t}" for t in TARGETS]
    return twins[cols].sort_values(["group_id", "row_idx"]).reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--code_dir", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="repository root (default: the repository of this file)")
    ap.add_argument("--out", type=Path, default=None, help="optional CSV of every twin vote")
    args = ap.parse_args(argv)
    twins = twin_groups(args.code_dir.resolve())
    n_groups = twins["group_id"].nunique()
    print(f"groups of identical feature vectors: {n_groups}; votes: {len(twins)}")
    for t in TARGETS:
        agree = n_groups - twins.loc[twins[f"differs_{t}"], "group_id"].nunique()
        print(f"  {t}: groups whose votes all agree = {agree}/{n_groups}")
    differing = twins[twins["differs_thermal_sensation"] | twins["differs_thermal_preference"]]
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 200):
        print(differing.drop(columns=[c for c in differing.columns if c.startswith("differs_")]).to_string(index=False))
    if args.out is not None:
        twins.to_csv(args.out, index=False)
        print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
