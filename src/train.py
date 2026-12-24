"""Train and compare interpretable models for CIAF prediction.

Models: Logistic Regression (baseline), Random Forest, XGBoost (if installed,
else sklearn GradientBoosting). Reports ROC-AUC, PR-AUC, Brier score with
stratified cross-validation, plus a hold-out test evaluation.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from src import load_config
from src.data_prep import feature_list

OUTDIR = "outputs"


def get_models(seed):
    """Each model is a Pipeline with median imputation INSIDE it, so the imputer
    is refit on the training fold only (no train/test leakage)."""
    imp = lambda: SimpleImputer(strategy="median")
    models = {
        "logreg": Pipeline([
            ("impute", imp()),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("impute", imp()),
            ("clf", RandomForestClassifier(
                n_estimators=400, max_depth=None, min_samples_leaf=20,
                class_weight="balanced", n_jobs=-1, random_state=seed)),
        ]),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([
            ("impute", imp()),
            ("clf", XGBClassifier(
                n_estimators=400, max_depth=5, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                random_state=seed, n_jobs=-1)),
        ])
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        models["gradient_boosting"] = Pipeline([
            ("impute", imp()),
            ("clf", GradientBoostingClassifier(random_state=seed)),
        ])
    return models


def main():
    cfg = load_config()
    df = pd.read_csv(cfg["data"]["processed"])
    feats = [c for c in feature_list(cfg) if c in df.columns]

    X = df[feats]                       # imputation happens inside each Pipeline
    y = df["ciaf"].astype(int)

    seed = cfg["modeling"]["random_seed"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg["modeling"]["test_size"],
        stratify=y, random_state=seed)

    cv = StratifiedKFold(cfg["modeling"]["cv_folds"], shuffle=True, random_state=seed)
    results = {}
    for name, model in get_models(seed).items():
        auc_cv = cross_val_score(model, Xtr, ytr, scoring="roc_auc", cv=cv).mean()
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        results[name] = {
            "cv_roc_auc": round(float(auc_cv), 4),
            "test_roc_auc": round(float(roc_auc_score(yte, p)), 4),
            "test_pr_auc": round(float(average_precision_score(yte, p)), 4),
            "test_brier": round(float(brier_score_loss(yte, p)), 4),
        }
        print(f"{name:18s} CV-AUC={results[name]['cv_roc_auc']:.3f}  "
              f"test-AUC={results[name]['test_roc_auc']:.3f}  "
              f"PR-AUC={results[name]['test_pr_auc']:.3f}  "
              f"Brier={results[name]['test_brier']:.3f}")

    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, "metrics.json"), "w") as f:
        json.dump({"n_train": len(Xtr), "n_test": len(Xte),
                   "prevalence": round(float(y.mean()), 4),
                   "features": feats, "results": results}, f, indent=2)
    print(f"\nSaved metrics -> {OUTDIR}/metrics.json")


if __name__ == "__main__":
    main()
