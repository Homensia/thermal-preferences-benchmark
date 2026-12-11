"""Figures 4 and 6 of the article, drawn from the tables of the figure package.

Reads ``table_heat_balance_indices.csv``, ``table_phase2_indomain.csv`` and
``table_phase3_zero_shot.csv`` of a figure package (the ``--out`` directory of
``python -m analysis.paper_figures``) and writes one PDF per panel, for
accuracy (``acc``) and macro-F1 (``f1``):

* ``heat_balance_{tsv7,tsv3}_{acc,f1}.pdf`` (Figure 4): heat-balance and
  adaptive heat-balance models, with the range of the seven Phase 2 models;
* ``zero_shot_{moujalled,hostein}_{acc,f1}.pdf`` (Figure 6): zero-shot results
  of RF, XGBoost and FTT on the three targets, beside the two majority-class
  references.

``plotted_values.csv`` lists every plotted value, read without rounding from
the tables. Nothing is trained; the output directory must be new or empty.

Usage (from the repository root):
    python analysis/article_figures.py --figures <figure package> --out <new directory>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TARGETS = [("thermal_sensation", "TSV-7"), ("TSV_3p", "TSV-3"), ("thermal_preference", "TPV")]
MODELS = [("RF", "RF", "#0072B2"), ("XGBoost", "XGBoost", "#D55E00"), ("FTT", "FTT", "#009E73")]
REF_COHORT = "Majority class"
REF_ASHRAE = "Majority_deployable_ASHRAE_train"
INDICES = ["PMV", "aPMV", "ePMV", "PTS_SET", "PTS_PET"]
METRICS = [("accuracy", "acc"), ("macro_f1", "f1")]
INK = "#222222"
BAR_GRAY = "#5B6770"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def _fmt(metric: str, value: float) -> str:
    return f"{100 * value:.0f}" if metric == "accuracy" else f"{value:.2f}"


def _axes(ax, metric: str):
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    if metric == "accuracy":
        ax.set_yticklabels(["0", "20", "40", "60", "80"])
        ax.set_ylabel("Accuracy (%)")
    else:
        ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
        ax.set_ylabel("Macro-F1")
    ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def zero_shot(records, FROZEN: Path, OUT: Path):
    df = pd.read_csv(FROZEN / "table_phase3_zero_shot.csv")
    series = list(MODELS) + [(REF_COHORT, "Cohort majority class", "#4D4D4D"),
                             (REF_ASHRAE, "ASHRAE-2022 majority class", "#B3B3B3")]
    width = 0.17
    for cohort in ("Moujalled", "Hostein"):
        for metric, tag in METRICS:
            fig, ax = plt.subplots(figsize=(3.4, 2.7))
            for t, (target, tlabel) in enumerate(TARGETS):
                sub = df[(df.cohort == cohort) & (df.target == target)].set_index("model")
                for m, (model, mlabel, colour) in enumerate(series):
                    value = float(sub.loc[model, metric])
                    x = t + (m - 2) * width
                    ax.bar(x, value, width * 0.9, color=colour, label=mlabel if t == 0 else None)
                    ax.text(x, value + 0.008, _fmt(metric, value), ha="center", va="bottom",
                            fontsize=6 if metric == "accuracy" else 5.2, color=INK)
                    records.append(("zero_shot", metric, cohort, tlabel, model, value))
            ax.set_xticks(range(len(TARGETS)))
            ax.set_xticklabels([label for _, label in TARGETS])
            _axes(ax, metric)
            handles, labels = ax.get_legend_handles_labels()
            order = [0, 3, 1, 4, 2]              # column-wise fill: models on row 1, references on row 2
            ax.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center",
                      bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.3, handlelength=1.2,
                      columnspacing=1.0, borderaxespad=0.2)
            fig.tight_layout(pad=0.4)
            fig.savefig(OUT / f"zero_shot_{cohort.lower()}_{tag}.pdf", bbox_inches="tight", pad_inches=0.02,
                        metadata={"CreationDate": None})
            plt.close(fig)


def heat_balance(records, FROZEN: Path, OUT: Path):
    df = pd.read_csv(FROZEN / "table_heat_balance_indices.csv")
    ml = pd.read_csv(FROZEN / "table_phase2_indomain.csv")
    for target, tlabel in TARGETS[:2]:
        sub = df[df.target == target].set_index("index")
        for metric, tag in METRICS:
            values = ml[ml.target == target][metric]
            low, high = float(values.min()), float(values.max())
            unit = " %" if metric == "accuracy" else ""
            fig, ax = plt.subplots(figsize=(3.4, 2.5))
            ax.axhspan(low, high, color="#0072B2", alpha=0.25, linewidth=0,
                       label=f"Seven Phase 2 models ({_fmt(metric, low)}\u2013{_fmt(metric, high)}{unit})")
            records.append(("heat_balance", metric, tlabel, "", "Phase 2 minimum", low))
            records.append(("heat_balance", metric, tlabel, "", "Phase 2 maximum", high))
            for i, name in enumerate(INDICES):
                value = float(sub.loc[name, metric])
                ax.bar(i, value, 0.62, color=BAR_GRAY)
                ax.text(i, value + 0.008, _fmt(metric, value), ha="center", va="bottom", fontsize=6.5, color=INK)
                records.append(("heat_balance", metric, tlabel, "", name, value))
                if metric == "accuracy":
                    records.append(("heat_balance", "coverage", tlabel, "", name, float(sub.loc[name, "coverage"])))
            ax.set_xticks(range(len(INDICES)))
            ax.set_xticklabels([f"{n.replace('_', ' ')}\n({100 * float(sub.loc[n, 'coverage']):.0f} %)"
                                for n in INDICES], fontsize=6.8)
            _axes(ax, metric)
            ax.legend(loc="upper left", frameon=False, fontsize=6.5, borderaxespad=0.1)
            fig.tight_layout(pad=0.4)
            fig.savefig(OUT / f"heat_balance_{tlabel.lower().replace('-', '')}_{tag}.pdf", metadata={"CreationDate": None})
            plt.close(fig)


def build(figures: Path, out: Path) -> pd.DataFrame:
    """Write the eight panels and ``plotted_values.csv`` into ``out``; return the plotted values."""
    figures, out = Path(figures), Path(out)
    for name in ("table_phase3_zero_shot.csv", "table_heat_balance_indices.csv", "table_phase2_indomain.csv"):
        if not (figures / name).is_file():
            raise FileNotFoundError(f"{figures / name}: not a figure package (run analysis.paper_figures first)")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    zero_shot(records, figures, out)
    heat_balance(records, figures, out)
    values = pd.DataFrame(records, columns=["figure", "metric", "panel", "group", "series", "value"])
    values.to_csv(out / "plotted_values.csv", index=False)
    return values


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", type=Path, required=True, help="figure package (output of analysis.paper_figures)")
    parser.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    args = parser.parse_args(argv)
    values = build(args.figures, args.out)
    print(f"wrote {len(list(args.out.glob('*.pdf')))} figure panels and plotted_values.csv ({len(values)} values) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
