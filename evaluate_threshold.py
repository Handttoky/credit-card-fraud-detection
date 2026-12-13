"""Compare two decision thresholds for one Random Forest on the ULB dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

SEED = 42
FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def best_f1_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # precision_recall_curve adds one endpoint without a matching threshold.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total != 0)
    return float(thresholds[np.argmax(f1)])


def evaluate(labels, scores, threshold):
    predictions = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def run(dataset, jobs):
    rows = pd.read_csv(dataset, usecols=[*FEATURES, "Class"])
    features = rows[FEATURES].astype(np.float32)
    labels = rows["Class"]
    if set(labels.unique()) != {0, 1} or features.isna().any().any():
        raise ValueError("Expected the ULB 2013 CSV with binary Class and complete features.")

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features, labels, test_size=0.4, stratify=labels, random_state=SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout, y_holdout, test_size=0.5, stratify=y_holdout, random_state=SEED
    )

    model = RandomForestClassifier(
        n_estimators=40, max_depth=14, min_samples_leaf=2, random_state=SEED, n_jobs=jobs
    )
    model.fit(x_train, y_train)
    threshold = best_f1_threshold(y_val, model.predict_proba(x_val)[:, 1])
    scores = model.predict_proba(x_test)[:, 1]
    return {
        "seed": SEED,
        "train_rows": len(y_train),
        "validation_rows": len(y_val),
        "test_rows": len(y_test),
        "test_fraud_rows": int(y_test.sum()),
        "test_average_precision": float(average_precision_score(y_test, scores)),
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
        "fixed": evaluate(y_test, scores, 0.5),
        "validation_f1": evaluate(y_test, scores, threshold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the ULB 2013 CSV")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel training workers")
    parser.add_argument("--output", type=Path, help="Optional path for the result JSON")
    args = parser.parse_args()

    result = json.dumps(run(args.csv, args.jobs), indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
