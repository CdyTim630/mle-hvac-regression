"""Refresh the experiment table from saved metric files (no fitting)."""
from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_hvac as core

SOURCES = {"baseline_public_1.87264": ROOT / "artifacts/validation_metrics.json"}
for family in ["global", "feature_search", "hurdle", "household_profiles"]:
    for p in (ROOT / "experiments/results" / family).glob("*/metrics.json"):
        SOURCES[f"{family}/{p.parent.name}"] = p

rows = []
for name, path in SOURCES.items():
    result = json.loads(path.read_text())
    for fold, record in result.items():
        if fold not in ["april", "september", "march", "august"]:
            continue
        if not isinstance(record, dict) or "overall" not in record:
            continue
        s = record["overall"]
        row = dict(candidate=name, fold=fold, weighted_mae=s.get("weighted_mae"), **s["mae"])
        row["metrics_file"] = str(path.relative_to(ROOT))
        rows.append(row)
table = pd.DataFrame(rows).sort_values(["fold", "weighted_mae"])
table.to_csv(ROOT / "experiments/results/experiment_summary.csv", index=False)
print(table.drop(columns="metrics_file").to_string(index=False))
