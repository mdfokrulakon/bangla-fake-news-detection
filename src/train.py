import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from .config import DATA_DIR, MODEL_PATH, REPORT_DIR
from .data import domain_split, load_data, random_split
from .model import DEPLOYABLE, fake_scores, make_models


def best_threshold(y, scores):
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "fake_precision": float(precision_score(y, pred, zero_division=0)),
        "fake_recall": float(recall_score(y, pred, zero_division=0)),
        "fake_f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }


def main(data_dir=DATA_DIR, min_df=2):
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    data = load_data(data_dir)
    train, val, test = random_split(data)
    print(f"Articles: {len(data)} | fake share: {data['y'].mean():.2%}")

    # 1. Compare models on validation data only
    fitted, rows = {}, {}
    for name, model in make_models(min_df).items():
        model.fit(train["text"], train["y"])
        scores = fake_scores(model, val["text"])
        thr = best_threshold(val["y"], scores)
        fitted[name] = (model, thr)
        rows[name] = metrics(val["y"], scores, thr)
    table = pd.DataFrame(rows).T
    print("\nValidation\n", table.round(3))
    table.to_csv(REPORT_DIR / "validation.csv")

    # 2. Test the chosen model once
    best = max(DEPLOYABLE, key=lambda n: rows[n]["pr_auc"])
    model, thr = fitted[best]
    scores = fake_scores(model, test["text"])
    result = {"model": best, "threshold": thr, "random_split_test": metrics(test["y"], scores, thr)}

    ConfusionMatrixDisplay.from_predictions(
        test["y"], (scores >= thr).astype(int), display_labels=["authentic", "fake"])
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # 3. Unseen publishers: threshold-free metric only
    aucs = []
    for tr, te in domain_split(data):
        if tr["y"].nunique() < 2 or te["y"].nunique() < 2:
            continue
        m = make_models(min_df)[best].fit(tr["text"], tr["y"])
        aucs.append(average_precision_score(te["y"], fake_scores(m, te["text"])))
    result["unseen_domain_pr_auc"] = float(np.mean(aucs)) if aucs else None
    result["unseen_domain_folds"] = len(aucs)

    (REPORT_DIR / "metrics.json").write_text(json.dumps(result, indent=2))
    joblib.dump({"pipeline": model, "threshold": thr, "name": best}, MODEL_PATH)
    print("\n", json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--min-df", type=int, default=2)
    args = ap.parse_args()
    main(args.data_dir, args.min_df)
