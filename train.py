"""Credit-card fraud scores for a later time window than the one used to fit them.

Author: Elliot Cassem

The script downloads the ULB/Worldline credit-card fraud dataset from OpenML,
checks its MD5, drops exact duplicate rows, and fits three class-weighted models
on the earliest half of the transactions. A decision threshold is chosen on the
next quarter. The last quarter is scored only after that choice is locked.
Metrics and charts are written under artifacts/.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "creditcard.arff"
ARTIFACT_DIR = ROOT / "artifacts"

# OpenML data id 1597, file id 1673544. This is the public ULB/Worldline
# credit-card file (Kaggle: mlg-ulb/creditcardfraud), not a resample.
DATA_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
DATA_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"
PUBLISHED_ROWS = 284_807
PUBLISHED_FRAUDS = 492

SEED = 42
HIGH_RECALL = 0.80
N_BOOTSTRAP = 1000

# Locked before looking at the test window.
LOGREG_PARAMS = {
    "class_weight": "balanced",
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": SEED,
}
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "random_state": SEED,
    "n_jobs": -1,
}
HGB_PARAMS = {
    "learning_rate": 0.08,
    "max_iter": 300,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 15,
    "l2_regularization": 0.1,
    "min_samples_leaf": 20,
    "class_weight": "balanced",
    "random_state": SEED,
}

DISPLAY_NAME = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Histogram gradient boosting",
}
# If validation PR-AUC and F1 tie, this order is the tie break.
MODEL_PREFERENCE = [
    "hist_gradient_boosting",
    "random_forest",
    "logistic_regression",
]
COLORS = {
    "logistic_regression": "#1F4E79",
    "random_forest": "#C47B2B",
    "hist_gradient_boosting": "#2E7D4F",
}
LINESTYLES = {
    "logistic_regression": "-",
    "random_forest": "--",
    "hist_gradient_boosting": "-.",
}

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = PCA_FEATURES + ["log_amount", "hour_sin", "hour_cos"]


def r4(value: float) -> float:
    return round(float(value), 4)


def r6(value: float) -> float:
    return round(float(value), 6)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset() -> None:
    """Download the OpenML ARFF when data/creditcard.arff is missing or mismatched."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists() and file_md5(DATA_PATH) == DATA_MD5:
        print(f"Using cached {DATA_PATH} (MD5 {DATA_MD5})")
        return
    print(f"Downloading {DATA_URL}")
    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "fraud-detection-portfolio/1.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response, DATA_PATH.open("wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    actual = file_md5(DATA_PATH)
    if actual != DATA_MD5:
        raise RuntimeError(f"MD5 mismatch for {DATA_PATH}: {actual} != {DATA_MD5}")
    print(f"Saved {DATA_PATH} ({DATA_PATH.stat().st_size} bytes, MD5 {actual})")


def load_raw_frame() -> pd.DataFrame:
    columns = ["Time", *PCA_FEATURES, "Amount", "Class"]
    with DATA_PATH.open() as handle:
        for line in handle:
            if line.strip().lower() == "@data":
                break
        else:
            raise RuntimeError("ARFF file has no @data section")
        frame = pd.read_csv(handle, header=None, names=columns)
    cleaned = (
        frame["Class"].astype(str).str.strip().str.replace("'", "", regex=False)
    )
    unexpected = sorted(set(cleaned.unique()) - {"0", "1"})
    if unexpected:
        raise RuntimeError(f"Unexpected Class values: {unexpected}")
    frame["Class"] = cleaned.astype(int)
    if len(frame) != PUBLISHED_ROWS or int(frame["Class"].sum()) != PUBLISHED_FRAUDS:
        raise RuntimeError(
            f"Expected {PUBLISHED_ROWS} rows and {PUBLISHED_FRAUDS} frauds, "
            f"got {len(frame)} rows and {int(frame['Class'].sum())} frauds"
        )
    if int(frame.isna().sum().sum()) != 0:
        raise RuntimeError("Dataset contains missing values")
    return frame


def prepare_modeling_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicate rows, then sort by time. Duplicate copies cannot sit in both splits."""
    duplicate_rows = int(raw.duplicated().sum())
    frame = raw.drop_duplicates().sort_values("Time", kind="mergesort").reset_index(drop=True)
    summary = {
        "raw_rows": int(len(raw)),
        "raw_frauds": int(raw["Class"].sum()),
        "raw_fraud_percent": r4(100.0 * raw["Class"].sum() / len(raw)),
        "duplicate_rows_removed": duplicate_rows,
        "rows": int(len(frame)),
        "frauds": int(frame["Class"].sum()),
        "fraud_percent": r4(100.0 * frame["Class"].sum() / len(frame)),
    }
    return frame, summary


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features only. No statistic is computed from other rows.

    Time in the source file is seconds since the first transaction, not a clock
    time. hour_sin and hour_cos are the position inside that 24-hour wrap.
    """
    features = frame[PCA_FEATURES].copy()
    features["log_amount"] = np.log1p(frame["Amount"].to_numpy(dtype=float))
    seconds = np.mod(frame["Time"].to_numpy(dtype=float), 86400.0)
    angle = 2.0 * np.pi * seconds / 86400.0
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)
    return features


def chronological_split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Earliest 50% train, next 25% validation, last 25% test, by row order."""
    n_rows = len(frame)
    train_end = n_rows // 2
    val_end = train_end + (n_rows - train_end) // 2
    return {
        "train": frame.iloc[:train_end].copy(),
        "validation": frame.iloc[train_end:val_end].copy(),
        "test": frame.iloc[val_end:].copy(),
    }


def split_summary(parts: dict[str, pd.DataFrame]) -> dict:
    summary = {}
    for name, part in parts.items():
        frauds = int(part["Class"].sum())
        summary[name] = {
            "rows": int(len(part)),
            "frauds": frauds,
            "fraud_percent": r4(100.0 * frauds / len(part)),
            "time_start": r4(float(part["Time"].iloc[0])),
            "time_end": r4(float(part["Time"].iloc[-1])),
        }
    boundary = float(parts["test"]["Time"].iloc[0])
    summary["shared_boundary_timestamp"] = {
        "time": r4(boundary),
        "validation_rows": int((parts["validation"]["Time"] == boundary).sum()),
        "test_rows": int((parts["test"]["Time"] == boundary).sum()),
    }
    return summary


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Fixed grid plus validation-score quantiles. Labels are not used."""
    quantiles = np.quantile(scores, np.linspace(0.01, 0.99, 199))
    grid = np.linspace(0.01, 0.99, 99)
    return np.unique(np.concatenate([quantiles, grid, [0.5]]))


def classification_counts(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = precision_score(y_true, predicted, zero_division=0)
    recall = recall_score(y_true, predicted, zero_division=0)
    f1 = f1_score(y_true, predicted, zero_division=0)
    metrics = {
        "threshold": r6(threshold),
        "precision": r4(precision),
        "recall": r4(recall),
        "f1": r4(f1),
        "accuracy": r4(accuracy_score(y_true, predicted)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "n_fraud": int(np.sum(y_true)),
        "alerts": int(predicted.sum()),
    }
    _assert_counts(metrics)
    return metrics


def _assert_counts(metrics: dict) -> None:
    total = metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"]
    if total != metrics["n"] or metrics["tp"] + metrics["fp"] != metrics["alerts"]:
        raise RuntimeError(f"Confusion-matrix counts do not add up: {metrics}")
    if metrics["tp"] + metrics["fp"] == 0:
        expected_precision = 0.0
    else:
        expected_precision = round(metrics["tp"] / (metrics["tp"] + metrics["fp"]), 4)
    if metrics["tp"] + metrics["fn"] == 0:
        expected_recall = 0.0
    else:
        expected_recall = round(metrics["tp"] / (metrics["tp"] + metrics["fn"]), 4)
    if metrics["precision"] != expected_precision or metrics["recall"] != expected_recall:
        raise RuntimeError(
            "Rounded precision/recall does not match the confusion matrix: "
            f"{metrics} vs {expected_precision}, {expected_recall}"
        )


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    return {
        "pr_auc": r4(average_precision_score(y_true, scores)),
        "roc_auc": r4(roc_auc_score(y_true, scores)),
        "pr_auc_unrounded": float(average_precision_score(y_true, scores)),
        "roc_auc_unrounded": float(roc_auc_score(y_true, scores)),
    }


def choose_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Max F1 on this split. Ties: higher precision, then a higher cutoff."""
    best_key = None
    best_threshold = 0.5
    for threshold in candidate_thresholds(scores):
        predicted = scores >= threshold
        f1 = f1_score(y_true, predicted, zero_division=0)
        precision = precision_score(y_true, predicted, zero_division=0)
        key = (f1, precision, float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def choose_high_recall_threshold(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Highest precision among cutoffs with recall >= HIGH_RECALL. None if none qualify."""
    best_key = None
    best_threshold = None
    for threshold in candidate_thresholds(scores):
        predicted = scores >= threshold
        recall = recall_score(y_true, predicted, zero_division=0)
        if recall < HIGH_RECALL:
            continue
        precision = precision_score(y_true, predicted, zero_division=0)
        key = (precision, recall, float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return best_threshold


def best_recall(y_true: np.ndarray, scores: np.ndarray) -> float:
    recalls = [
        recall_score(y_true, scores >= threshold, zero_division=0)
        for threshold in candidate_thresholds(scores)
    ]
    return r4(max(recalls) if recalls else 0.0)


def build_models() -> dict:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**LOGREG_PARAMS)),
            ]
        ),
        "random_forest": RandomForestClassifier(**RF_PARAMS),
        "hist_gradient_boosting": HistGradientBoostingClassifier(**HGB_PARAMS),
    }


def positive_scores(model, features: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def select_model(validation_pr_auc: dict[str, float], validation_f1: dict[str, float]) -> str:
    preference = {name: index for index, name in enumerate(MODEL_PREFERENCE)}
    return max(
        validation_pr_auc,
        key=lambda name: (
            validation_pr_auc[name],
            validation_f1[name],
            -preference[name],
        ),
    )


def bootstrap_test(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Percentile intervals from resampling test transactions independently."""
    rng = np.random.default_rng(SEED)
    collected = {key: [] for key in ("precision", "recall", "f1", "pr_auc")}
    n_rows = len(y_true)
    for _ in range(N_BOOTSTRAP):
        index = rng.integers(0, n_rows, n_rows)
        y_sample = y_true[index]
        score_sample = scores[index]
        n_fraud = int(y_sample.sum())
        if n_fraud == 0 or n_fraud == n_rows:
            continue
        predicted = (score_sample >= threshold).astype(int)
        collected["precision"].append(precision_score(y_sample, predicted, zero_division=0))
        collected["recall"].append(recall_score(y_sample, predicted, zero_division=0))
        collected["f1"].append(f1_score(y_sample, predicted, zero_division=0))
        collected["pr_auc"].append(average_precision_score(y_sample, score_sample))
    intervals = {}
    for key, values in collected.items():
        array = np.asarray(values, dtype=float)
        intervals[key] = {
            "low": r4(np.percentile(array, 2.5)),
            "high": r4(np.percentile(array, 97.5)),
            "n_valid": int(array.size),
        }
    return {
        "resamples": N_BOOTSTRAP,
        "seed": SEED,
        "note": (
            "95% percentile interval from resampling test rows independently. "
            "This ignores temporal correlation, so it understates some sources of uncertainty."
        ),
        "intervals": intervals,
    }


def amount_stats(frame: pd.DataFrame) -> dict:
    stats = {}
    for label, class_value in (("legitimate", 0), ("fraud", 1)):
        amounts = frame.loc[frame["Class"] == class_value, "Amount"]
        stats[label] = {
            "median": round(float(amounts.median()), 2),
            "p95": round(float(amounts.quantile(0.95)), 2),
        }
    return stats


def training_hour_rates(train: pd.DataFrame) -> list[dict]:
    hours = np.floor(np.mod(train["Time"].to_numpy(dtype=float), 86400.0) / 3600.0).astype(int)
    rows = []
    for hour in range(24):
        mask = hours == hour
        transactions = int(mask.sum())
        frauds = int(train.loc[mask, "Class"].sum()) if transactions else 0
        rate = r4(100.0 * frauds / transactions) if transactions else 0.0
        rows.append(
            {
                "hour_bin": hour,
                "transactions": transactions,
                "frauds": frauds,
                "fraud_percent": rate,
            }
        )
    return rows


def style_axes() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "-",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "legend.frameon": False,
        }
    )


def save_current(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Wrote {path}")


def plot_eda(frame: pd.DataFrame, hour_rows: list[dict]) -> None:
    style_axes()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))

    counts = frame["Class"].value_counts().sort_index()
    axes[0].bar(
        ["Legitimate", "Fraud"],
        [int(counts.get(0, 0)), int(counts.get(1, 0))],
        color=["#4C78A8", "#E45756"],
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Transactions (log scale)")
    axes[0].set_title("Class counts after deduplication")
    for index, value in enumerate([int(counts.get(0, 0)), int(counts.get(1, 0))]):
        axes[0].text(index, value, f" {value:,}", va="bottom", ha="center")

    bins = np.linspace(0, np.log1p(frame["Amount"].max()), 40)
    for class_value, label, color in (
        (0, "Legitimate", "#4C78A8"),
        (1, "Fraud", "#E45756"),
    ):
        axes[1].hist(
            np.log1p(frame.loc[frame["Class"] == class_value, "Amount"]),
            bins=bins,
            density=True,
            alpha=0.55,
            label=label,
            color=color,
        )
    axes[1].set_xlabel("log(1 + amount)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Amount is not a simple fraud flag")
    axes[1].legend()

    axes[2].bar(
        [row["hour_bin"] for row in hour_rows],
        [row["fraud_percent"] for row in hour_rows],
        color="#1F4E79",
        width=0.9,
    )
    axes[2].set_xlabel("Hours since the first transaction, wrapped at 24")
    axes[2].set_ylabel("Fraud percent")
    axes[2].set_title("Training window, not local clock time")
    axes[2].set_xlim(-0.5, 23.5)

    fig.suptitle("European card transactions, September 2013", fontsize=13, fontweight="semibold")
    save_current(ARTIFACT_DIR / "eda.png")


def plot_pr_curves(y_test: np.ndarray, test_scores: dict[str, np.ndarray], f1_thresholds: dict[str, float]) -> None:
    style_axes()
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    prevalence = float(np.mean(y_test))
    ax.hlines(
        prevalence,
        0,
        1,
        colors="#666666",
        linestyles=":",
        label=f"No-skill PR-AUC ({r4(prevalence):.4f})",
    )
    for name, scores in test_scores.items():
        precision, recall, _ = precision_recall_curve(y_test, scores)
        ax.plot(
            recall,
            precision,
            color=COLORS[name],
            linestyle=LINESTYLES[name],
            linewidth=2,
            label=f"{DISPLAY_NAME[name]} ({r4(average_precision_score(y_test, scores)):.4f})",
        )
        threshold = f1_thresholds[name]
        predicted = scores >= threshold
        ax.scatter(
            recall_score(y_test, predicted, zero_division=0),
            precision_score(y_test, predicted, zero_division=0),
            color=COLORS[name],
            s=36,
            zorder=3,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Test precision-recall. Dots are validation F1 cutoffs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save_current(ARTIFACT_DIR / "pr_curve.png")


def plot_roc_curves(y_test: np.ndarray, test_scores: dict[str, np.ndarray]) -> None:
    style_axes()
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], color="#666666", linestyle=":", label="No-skill ROC-AUC (0.5000)")
    for name, scores in test_scores.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        ax.plot(
            fpr,
            tpr,
            color=COLORS[name],
            linestyle=LINESTYLES[name],
            linewidth=2,
            label=f"{DISPLAY_NAME[name]} ({r4(roc_auc_score(y_test, scores)):.4f})",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Test ROC")
    ax.legend(loc="lower right")
    save_current(ARTIFACT_DIR / "roc_curve.png")


def plot_threshold_tradeoff(
    y_val: np.ndarray,
    scores: np.ndarray,
    f1_threshold: float,
    high_recall_threshold: float | None,
    model_name: str,
) -> None:
    style_axes()
    grid = np.linspace(0.01, 0.99, 99)
    precision, recall, f1 = [], [], []
    for threshold in grid:
        predicted = scores >= threshold
        precision.append(precision_score(y_val, predicted, zero_division=0))
        recall.append(recall_score(y_val, predicted, zero_division=0))
        f1.append(f1_score(y_val, predicted, zero_division=0))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(grid, precision, label="Precision", color="#1F4E79", linewidth=2)
    ax.plot(grid, recall, label="Recall", color="#E45756", linewidth=2)
    ax.plot(grid, f1, label="F1", color="#2E7D4F", linewidth=2)
    ax.axvline(f1_threshold, color="#333333", linestyle="--", label=f"F1 cutoff ({f1_threshold:.4f})")
    if high_recall_threshold is not None:
        ax.axvline(
            high_recall_threshold,
            color="#C47B2B",
            linestyle=":",
            label=f"Recall ≥ {HIGH_RECALL:.2f} cutoff ({high_recall_threshold:.4f})",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Score cutoff")
    ax.set_ylabel("Validation metric")
    ax.set_title(f"Validation tradeoff — {DISPLAY_NAME[model_name]}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    save_current(ARTIFACT_DIR / "threshold_tradeoff.png")


def plot_confusion(y_test: np.ndarray, scores: np.ndarray, threshold: float, model_name: str) -> None:
    style_axes()
    predicted = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test confusion — {DISPLAY_NAME[model_name]}\nF1 cutoff {threshold:.4f}")
    ax.grid(False)
    for row in range(2):
        for col in range(2):
            value = int(matrix[row, col])
            color = "white" if value > matrix.max() / 2 else "#1a1a1a"
            ax.text(col, row, f"{value:,}", ha="center", va="center", color=color, fontsize=13)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    save_current(ARTIFACT_DIR / "confusion_matrix.png")


def plot_importance(importance: pd.DataFrame, model_name: str) -> None:
    style_axes()
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.barh(
        top["feature"],
        top["mean"],
        xerr=top["std"],
        color="#1F4E79",
        ecolor="#7f8c9b",
        capsize=2,
    )
    ax.set_xlabel("Drop in validation PR-AUC when the column is shuffled")
    ax.set_title(f"Permutation importance — {DISPLAY_NAME[model_name]}")
    save_current(ARTIFACT_DIR / "feature_importance.png")


def converged_logistic(model) -> bool:
    classifier = model.named_steps["clf"]
    return bool(np.max(classifier.n_iter_) < classifier.max_iter)


def main() -> None:
    started = time.perf_counter()
    download_dataset()
    raw = load_raw_frame()
    frame, dataset_summary = prepare_modeling_frame(raw)
    parts = chronological_split(frame)
    dataset_summary["amount_by_class"] = amount_stats(frame)
    hour_rows = training_hour_rates(parts["train"])
    features = {name: make_features(part) for name, part in parts.items()}
    labels = {name: part["Class"].to_numpy(dtype=int) for name, part in parts.items()}

    print(
        "Split sizes:",
        {name: f"{summary['rows']} rows, {summary['frauds']} frauds" for name, summary in split_summary(parts).items() if name != "shared_boundary_timestamp"},
    )

    models = build_models()
    validation_scores: dict[str, np.ndarray] = {}
    fit_notes: dict[str, dict] = {}
    for name, model in models.items():
        fit_started = time.perf_counter()
        model.fit(features["train"], labels["train"])
        validation_scores[name] = positive_scores(model, features["validation"])
        note = {"fit_seconds": r4(time.perf_counter() - fit_started)}
        if name == "logistic_regression":
            note["converged"] = converged_logistic(model)
        if name == "hist_gradient_boosting":
            note["n_iter_"] = int(model.n_iter_)
        fit_notes[name] = note
        ranking = ranking_metrics(labels["validation"], validation_scores[name])
        print(
            f"fit {name} in {note['fit_seconds']}s | validation PR-AUC {ranking['pr_auc']:.4f} "
            f"ROC-AUC {ranking['roc_auc']:.4f}"
        )

    f1_thresholds = {
        name: choose_f1_threshold(labels["validation"], scores)
        for name, scores in validation_scores.items()
    }
    high_recall_thresholds = {
        name: choose_high_recall_threshold(labels["validation"], scores)
        for name, scores in validation_scores.items()
    }
    validation_f1 = {
        name: f1_score(
            labels["validation"],
            validation_scores[name] >= f1_thresholds[name],
            zero_division=0,
        )
        for name in models
    }
    validation_pr = {
        name: float(average_precision_score(labels["validation"], validation_scores[name]))
        for name in models
    }
    selected = select_model(validation_pr, validation_f1)
    print(f"Selected {selected} from validation PR-AUC before scoring the test window")

    # Test scores are computed only after the model and its cutoffs are locked.
    test_scores = {name: positive_scores(model, features["test"]) for name, model in models.items()}

    model_reports = {}
    for name in models:
        val_scores = validation_scores[name]
        heldout_scores = test_scores[name]
        high_threshold = high_recall_thresholds[name]
        model_reports[name] = {
            "display_name": DISPLAY_NAME[name],
            "fit": fit_notes[name],
            "validation_ranking": ranking_metrics(labels["validation"], val_scores),
            "test_ranking": ranking_metrics(labels["test"], heldout_scores),
            "f1_cutoff": {
                "rule": "Maximize F1 on the validation window. Ties prefer higher precision, then a higher cutoff.",
                "validation": classification_counts(labels["validation"], val_scores, f1_thresholds[name]),
                "test": classification_counts(labels["test"], heldout_scores, f1_thresholds[name]),
            },
            "high_recall_cutoff": None
            if high_threshold is None
            else {
                "rule": (
                    f"On the validation window, among cutoffs with recall >= {HIGH_RECALL:.2f}, "
                    "maximize precision. Ties prefer higher recall, then a higher cutoff."
                ),
                "target_recall": HIGH_RECALL,
                "validation": classification_counts(labels["validation"], val_scores, high_threshold),
                "test": classification_counts(labels["test"], heldout_scores, high_threshold),
            },
            "best_validation_recall_on_grid": best_recall(labels["validation"], val_scores),
            "test_at_0_5": classification_counts(labels["test"], heldout_scores, 0.5),
        }

    selected_threshold = f1_thresholds[selected]
    importance = permutation_importance(
        models[selected],
        features["validation"],
        labels["validation"],
        scoring="average_precision",
        n_repeats=5,
        random_state=SEED,
        n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "mean": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mean", ascending=False)
    importance_records = [
        {"feature": row.feature, "mean_pr_auc_drop": r6(row.mean), "std": r6(row.std)}
        for row in importance_frame.itertuples(index=False)
    ]

    test_prevalence = float(np.mean(labels["test"]))
    majority_accuracy = float(np.mean(labels["test"] == 0))
    payload = {
        "author": "Elliot Cassem",
        "dataset": {
            "name": "Credit Card Fraud Detection",
            "provider": "Machine Learning Group, Université Libre de Bruxelles (ULB) and Worldline",
            "openml_id": 1597,
            "download_url": DATA_URL,
            "md5": DATA_MD5,
            "license": "Open Database License (ODbL) v1.0 and Database Contents License (DbCL) v1.0",
            "license_urls": [
                "https://opendatacommons.org/licenses/odbl/1-0/",
                "https://opendatacommons.org/licenses/dbcl/1-0/",
            ],
            "citation": (
                "Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. "
                "Calibrating Probability with Undersampling for Unbalanced Classification. "
                "In Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015."
            ),
            **dataset_summary,
        },
        "split": split_summary(parts),
        "features": FEATURE_COLUMNS,
        "hyperparameters": {
            "logistic_regression": LOGREG_PARAMS,
            "random_forest": {key: value for key, value in RF_PARAMS.items() if key != "n_jobs"},
            "hist_gradient_boosting": HGB_PARAMS,
        },
        "class_weight": "balanced (random forest: balanced_subsample)",
        "score_note": (
            "Cutoffs are applied to predict_proba scores. class_weight='balanced' shifts those "
            "scores; they are not calibrated fraud probabilities."
        ),
        "selection_rule": (
            "Select the model with the highest validation PR-AUC. Ties prefer higher validation "
            "F1 at the F1 cutoff, then histogram gradient boosting, random forest, logistic regression."
        ),
        "selected_model": selected,
        "models": model_reports,
        "baseline": {
            "test_prevalence": r4(test_prevalence),
            "test_majority_class_accuracy": r4(majority_accuracy),
            "no_skill_pr_auc": r4(test_prevalence),
            "no_skill_roc_auc": 0.5,
        },
        "selected_model_test_bootstrap_95ci": bootstrap_test(
            labels["test"], test_scores[selected], selected_threshold
        ),
        "permutation_importance_validation": {
            "model": selected,
            "scoring": "average_precision",
            "n_repeats": 5,
            "rows": int(len(labels["validation"])),
            "features": importance_records,
        },
        "training_window_fraud_percent_by_hour": hour_rows,
        "runtime_seconds": r4(time.perf_counter() - started),
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = ARTIFACT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {metrics_path}")

    plot_eda(frame, hour_rows)
    plot_pr_curves(labels["test"], test_scores, f1_thresholds)
    plot_roc_curves(labels["test"], test_scores)
    plot_threshold_tradeoff(
        labels["validation"],
        validation_scores[selected],
        f1_thresholds[selected],
        high_recall_thresholds[selected],
        selected,
    )
    plot_confusion(labels["test"], test_scores[selected], selected_threshold, selected)
    plot_importance(importance_frame, selected)

    chosen = model_reports[selected]
    print("SELECTED", selected)
    print("TEST F1 CUTOFF", json.dumps(chosen["f1_cutoff"]["test"]))
    print("TEST HIGH RECALL", json.dumps(chosen["high_recall_cutoff"]))
    print("TEST AT 0.5", json.dumps(chosen["test_at_0_5"]))
    print("TEST RANKING", json.dumps(chosen["test_ranking"]))
    print("VAL RANKING", json.dumps({name: model_reports[name]["validation_ranking"]["pr_auc"] for name in models}))
    print(f"Runtime seconds: {payload['runtime_seconds']}")


if __name__ == "__main__":
    main()
