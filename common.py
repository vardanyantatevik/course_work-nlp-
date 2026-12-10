# Ընդհանուր ֆունկցիաներ՝ տվյալների բեռնում և բոլոր մոդելների գնահատում
from pathlib import Path
import json
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def load_data():
    train_path = DATA_DIR / "train_clean.csv"
    test_path = DATA_DIR / "test_clean.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Չկան data/train_clean.csv և data/test_clean.csv ֆայլերը։ "
            "Նախ գործարկեք 01_preprocessing.py-ը։"
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)


def _safe_name(name):
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()


def evaluate(model_name, y_true, y_pred):
    """Հաշվում է macro Precision/Recall/F1, Accuracy և պահպանում confusion matrix-ը։"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }

    results_path = RESULTS_DIR / "results.json"
    if results_path.exists():
        with results_path.open("r", encoding="utf-8") as f:
            all_results = json.load(f)
    else:
        all_results = {}

    all_results[model_name] = metrics
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    # Դասերի նույն հերթականությունը պահվում է confusion matrix-ի CSV-ում և գրաֆիկում։
    labels = np.unique(y_true)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    safe = _safe_name(model_name)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.index.name = "Actual"
    cm_df.columns.name = "Predicted"
    cm_df.to_csv(RESULTS_DIR / f"confusion_matrix_{safe}.csv", encoding="utf-8-sig")


    fig, ax = plt.subplots(figsize=(15, 13))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    if len(labels) <= 30:
        ax.set_xticks(range(len(labels)), labels=labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=7)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"confusion_matrix_{safe}.png", dpi=180)
    plt.close(fig)

    # Յուրաքանչյուր մոդելի առանձին մանրամասն հաշվետվություն։
    report = classification_report(y_true, y_pred, zero_division=0)
    (RESULTS_DIR / f"classification_report_{safe}.txt").write_text(
        report, encoding="utf-8"
    )

    print(
        f"{model_name}: accuracy={accuracy:.4f}, "
        f"precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}"
    )
    print(f"Պահպանվեցին՝ results.json, confusion_matrix_{safe}.csv/.png")
    return metrics
