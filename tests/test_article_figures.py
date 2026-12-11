"""Figures 4 and 6 of the article (analysis/article_figures.py) and the twin-vote examples (Table S2)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))

import article_figures  # noqa: E402
import twin_vote_examples  # noqa: E402

TARGETS = ["thermal_sensation", "TSV_3p", "thermal_preference"]


def _package(directory: Path) -> Path:
    """A figure package reduced to the three tables read by article_figures (synthetic values)."""
    directory.mkdir()
    rows, value = [], 0.10
    for cohort in ("Moujalled", "Hostein"):
        for target in TARGETS:
            for model in ("RF", "XGBoost", "FTT", "Majority class", "Majority_deployable_ASHRAE_train"):
                value += 0.01
                rows.append({"cohort": cohort, "target": target, "model": model, "n": 10,
                             "accuracy": value, "macro_f1": value / 2})
    pd.DataFrame(rows).to_csv(directory / "table_phase3_zero_shot.csv", index=False)
    rows = [{"index": name, "target": target, "coverage": 0.5 + 0.1 * k, "accuracy": 0.30 + 0.01 * k,
             "macro_f1": 0.10 + 0.01 * k}
            for target in TARGETS[:2] for k, name in enumerate(article_figures.INDICES)]
    pd.DataFrame(rows).to_csv(directory / "table_heat_balance_indices.csv", index=False)
    rows = [{"target": target, "model": f"m{k}", "accuracy": 0.50 + 0.01 * k, "macro_f1": 0.40 + 0.01 * k}
            for target in TARGETS for k in range(7)]
    pd.DataFrame(rows).to_csv(directory / "table_phase2_indomain.csv", index=False)
    return directory


def test_panels_and_plotted_values(tmp_path):
    package = _package(tmp_path / "package")
    values = article_figures.build(package, tmp_path / "out")
    names = sorted(p.name for p in (tmp_path / "out").glob("*.pdf"))
    assert names == sorted(f"{stem}_{tag}.pdf"
                           for stem in ("heat_balance_tsv7", "heat_balance_tsv3", "zero_shot_moujalled",
                                        "zero_shot_hostein") for tag in ("acc", "f1"))
    zero = pd.read_csv(package / "table_phase3_zero_shot.csv")
    plotted = values[values.figure == "zero_shot"]
    assert len(plotted) == 2 * len(zero)                    # accuracy and macro-F1 of every row
    row = zero.iloc[7]
    label = dict(article_figures.TARGETS)[row.target]
    hit = plotted[(plotted.panel == row.cohort) & (plotted.group == label) & (plotted.series == row.model)]
    assert sorted(hit.value) == pytest.approx(sorted([row.accuracy, row.macro_f1]))
    band = values[(values.figure == "heat_balance") & (values.metric == "accuracy")
                  & values.series.str.startswith("Phase 2")]
    assert sorted(band[band.panel == "TSV-7"].value) == pytest.approx([0.50, 0.56])


def test_output_directory_must_be_empty(tmp_path):
    package = _package(tmp_path / "package")
    out = tmp_path / "out"
    out.mkdir()
    (out / "kept.txt").write_text("x")
    with pytest.raises(FileExistsError):
        article_figures.build(package, out)
    with pytest.raises(FileNotFoundError):
        article_figures.build(tmp_path / "missing", tmp_path / "out2")


def test_twin_votes_of_the_shipped_cohort():
    twins = twin_vote_examples.twin_groups(ROOT)
    assert twins["group_id"].nunique() == 22 and len(twins) == 47
    agree = {t: 22 - twins.loc[twins[f"differs_{t}"], "group_id"].nunique() for t in TARGETS}
    assert agree == {"thermal_sensation": 14, "TSV_3p": 17, "thermal_preference": 17}
