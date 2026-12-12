"""Report completed fixed-configuration forward checks without model selection."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_hvac as core


def main():
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl").set_index("id", drop=False)
    rows = []
    reference_ids = {}
    for fold in ["march", "august"]:
        for variant in ["baseline", "frozen_v2", "frozen_v3", "frozen_v4"]:
            folder = ROOT / "optimized" / variant / fold
            if not (folder / "metrics.json").exists():
                continue
            ids = np.load(folder / "ids.npy")
            prediction = np.load(folder / "predictions.npy")
            if len(np.unique(ids)) != len(ids):
                raise ValueError("Duplicate validation IDs")
            if fold in reference_ids:
                np.testing.assert_array_equal(ids, reference_ids[fold])
            reference_ids[fold] = ids
            report = core.score(raw.loc[ids], prediction)
            saved = json.loads((folder / "metrics.json").read_text())["overall"]
            np.testing.assert_allclose(report["weighted_mae"], saved["weighted_mae"], rtol=0, atol=1e-12)
            rows.append(dict(fold=fold, variant=variant, weighted_mae=report["weighted_mae"],
                             observed_rows=report["observed_rows"][core.TARGETS[0]], **report["mae"]))
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("No completed fixed validation artifacts")
    baselines = result[result.variant == "baseline"].set_index("fold").weighted_mae
    result["relative_improvement_pct"] = 100 * (1 - result.weighted_mae / result.fold.map(baselines))
    destination = ROOT / "optimized/comparison"
    destination.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination / "fixed_validation.csv", index=False)
    print(result.to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    colors = ["#3B6E91", "#3E9F8B", "#E2AF4A", "#A77799"]
    for ax, fold in zip(axes, ["march", "august"]):
        subset = result[result.fold == fold]
        bottom = np.zeros(len(subset))
        for target, weight, color in zip(core.TARGETS, core.WEIGHTS, colors):
            contribution = subset[target].to_numpy() * weight
            ax.bar(subset.variant, contribution, bottom=bottom, color=color, label=target)
            bottom += contribution
        for index, value in enumerate(bottom):
            ax.text(index, value + .03, f"{value:.4f}", ha="center", fontsize=10)
        ax.set_title(f"{fold.title()} forward check")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Weighted raw-unit MAE (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Frozen settings; no early stopping on these folds")
    fig.text(.5, .07, "Both folds informed candidate decisions; these are robustness checks, not a hidden leaderboard.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .12, 1, .95))
    fig.savefig(destination / "fixed_validation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
