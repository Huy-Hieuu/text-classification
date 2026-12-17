"""Shared evaluation: every method is scored the same way on the same 500 test questions."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .data import LABELS, RESULTS_DIR

METRICS_DIR = RESULTS_DIR / "metrics"


def evaluate(
    method: str,
    group: str,
    y_true: list[str],
    y_pred: list[str],
    seconds: float,
    cost_usd: float = 0.0,
    notes: str = "",
    save: bool = True,
) -> dict:
    """Score predictions, print a report and save a JSON record under results/metrics/.

    Predictions outside LABELS (e.g. an unparseable LLM answer) count as errors.
    ``seconds`` is the wall-clock time to produce the test predictions
    (training time included for trained models, see ``notes``).
    """
    y_true, y_pred = list(y_true), list(y_pred)
    record = {
        "method": method,
        "group": group,
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "invalid": sum(p not in LABELS for p in y_pred),
        "seconds": round(seconds, 1),
        "cost_usd": round(cost_usd, 4),
        "notes": notes,
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "y_pred": y_pred,
    }
    print(f"{method}: accuracy={record['accuracy']:.4f}  macro-F1={record['macro_f1']:.4f}  "
          f"invalid={record['invalid']}  time={record['seconds']}s  cost=${record['cost_usd']}")
    print(classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0))
    if save:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        (METRICS_DIR / f"{method}.json").write_text(json.dumps(record, indent=1))
    return record


def plot_confusion(record: dict, ax=None):
    ax = ax or plt.subplots(figsize=(5, 4))[1]
    ConfusionMatrixDisplay(confusion_matrix=pd.DataFrame(record["confusion"]).values,
                           display_labels=LABELS).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{record['method']} (acc={record['accuracy']:.3f})")
    return ax


def load_all() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(METRICS_DIR.glob("*.json"))]


def summary_table(records: list[dict] | None = None) -> pd.DataFrame:
    records = load_all() if records is None else records
    df = pd.DataFrame(records)[
        ["group", "method", "accuracy", "macro_f1", "invalid", "seconds", "cost_usd", "notes"]
    ]
    return df.sort_values("accuracy", ascending=False).reset_index(drop=True)
