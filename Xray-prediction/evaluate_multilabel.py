"""Evaluate patient-level multilabel predictions and derive validation thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


CLASS_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
    "Fibrosis", "Pleural_Thickening", "Hernia",
]


def expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    ece = 0.0
    for index in range(bins):
        mask = (y_score >= edges[index]) & (
            y_score < edges[index + 1] if index < bins - 1 else y_score <= edges[index + 1]
        )
        if mask.any():
            ece += mask.sum() / total * abs(float(y_true[mask].mean()) - float(y_score[mask].mean()))
    return float(ece)


def select_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], y_score)))
    scored = []
    for threshold in candidates:
        score = f1_score(y_true, y_score >= threshold, zero_division=0)
        scored.append((float(score), -abs(float(threshold) - 0.5), float(threshold)))
    return max(scored)[2]


def class_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    threshold = select_f1_threshold(y_true, y_score)
    result = {
        "positive_count": int(y_true.sum()),
        "negative_count": int(len(y_true) - y_true.sum()),
        "average_precision": None,
        "roc_auc": None,
        "brier_score": float(np.mean((y_score - y_true) ** 2)),
        "expected_calibration_error_10_bins": expected_calibration_error(y_true, y_score),
        "validation_f1_threshold": threshold,
        "f1_at_0_5": float(f1_score(y_true, y_score >= 0.5, zero_division=0)),
        "f1_at_validation_threshold": float(f1_score(y_true, y_score >= threshold, zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        result["average_precision"] = float(average_precision_score(y_true, y_score))
        result["roc_auc"] = float(roc_auc_score(y_true, y_score))
    tn, fp, fn, tp = confusion_matrix(y_true, y_score >= threshold, labels=[0, 1]).ravel()
    result["sensitivity_at_validation_threshold"] = float(tp / max(tp + fn, 1))
    result["specificity_at_validation_threshold"] = float(tn / max(tn + fp, 1))
    return result


def load_aligned_tables(labels_path: Path, scores_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(labels_path)
    scores = pd.read_csv(scores_path)
    required = ["patient_id", *CLASS_NAMES]
    for table_name, table in (("labels", labels), ("scores", scores)):
        missing = [column for column in required if column not in table.columns]
        if missing:
            raise ValueError(f"{table_name} CSV is missing required columns: {missing}")
        if table["patient_id"].duplicated().any():
            raise ValueError(f"{table_name} CSV must have one row per patient_id.")
    if set(labels.patient_id) != set(scores.patient_id):
        raise ValueError("Labels and scores must contain the same patient_id values.")
    if labels.empty:
        raise ValueError("Evaluation CSVs must contain at least one patient.")
    labels = labels.set_index("patient_id").loc[scores.patient_id, CLASS_NAMES]
    scores = scores.set_index("patient_id")[CLASS_NAMES]
    y_true = labels.to_numpy(dtype=np.float64)
    y_score = scores.to_numpy(dtype=np.float64)
    if not np.isfinite(y_true).all() or not np.isin(y_true, [0.0, 1.0]).all():
        raise ValueError("Label columns must contain only finite 0/1 values.")
    if not np.isfinite(y_score).all() or (y_score < 0).any() or (y_score > 1).any():
        raise ValueError("Score columns must contain finite values in [0, 1].")
    return labels, scores


def plot_diagnostics(labels: pd.DataFrame, scores: pd.DataFrame, metrics: dict, output: Path) -> None:
    names = CLASS_NAMES
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    positions = np.arange(len(names))
    auc = [metrics[name]["roc_auc"] or 0.0 for name in names]
    ap = [metrics[name]["average_precision"] or 0.0 for name in names]
    width = 0.38
    axes[0].bar(positions - width / 2, auc, width, label="ROC-AUC")
    axes[0].bar(positions + width / 2, ap, width, label="Average precision")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Per-class ranking performance")
    axes[0].set_xticks(positions, names, rotation=70, ha="right")
    axes[0].legend()

    for name in names:
        truth = labels[name].to_numpy(dtype=np.float64)
        probability = scores[name].to_numpy(dtype=np.float64)
        edges = np.linspace(0.0, 1.0, 11)
        predicted, observed = [], []
        for i in range(10):
            mask = (probability >= edges[i]) & (
                probability < edges[i + 1] if i < 9 else probability <= edges[i + 1]
            )
            if mask.any():
                predicted.append(float(probability[mask].mean()))
                observed.append(float(truth[mask].mean()))
        if predicted:
            axes[1].plot(predicted, observed, marker=".", alpha=0.65, label=name)
    axes[1].plot([0, 1], [0, 1], "--", color="#333", label="Ideal")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Mean predicted score")
    axes[1].set_ylabel("Observed positive rate")
    axes[1].set_title("Per-class calibration (10 bins)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="Patient-level binary labels CSV.")
    parser.add_argument("--scores", type=Path, required=True, help="Patient-level model score CSV.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--thresholds-out", type=Path, required=True,
        help="Write validation-optimized thresholds here; promote only after review.",
    )
    args = parser.parse_args()

    labels, scores = load_aligned_tables(args.labels, args.scores)
    metrics = {
        name: class_metrics(labels[name].to_numpy(dtype=np.float64), scores[name].to_numpy(dtype=np.float64))
        for name in CLASS_NAMES
    }
    macro = {}
    for key in ("roc_auc", "average_precision", "brier_score", "expected_calibration_error_10_bins"):
        values = [entry[key] for entry in metrics.values() if entry[key] is not None]
        macro[key] = float(np.mean(values)) if values else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.thresholds_out.parent.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"patient_count": len(labels), "macro": macro, "per_class": metrics}, indent=2),
        encoding="utf-8",
    )
    args.thresholds_out.write_text(
        json.dumps({name: metrics[name]["validation_f1_threshold"] for name in CLASS_NAMES}, indent=2),
        encoding="utf-8",
    )
    plot_diagnostics(labels, scores, metrics, args.output_dir / "per_class_diagnostics.png")
    print(f"Evaluated {len(labels)} patients across {len(CLASS_NAMES)} labels.")
    print(f"Metrics: {args.output_dir / 'metrics.json'}")
    print(f"Diagnostics: {args.output_dir / 'per_class_diagnostics.png'}")
    print(f"Validation decision thresholds: {args.thresholds_out}")


if __name__ == "__main__":
    main()
