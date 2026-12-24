"""Interpret the model with SHAP and quantify the ECONOMIC feature share.

Answers RQ2: what fraction of the model's predictive importance is carried by
economic features (wealth quintile, wealth factor score, insurance, maternal
employment)? Falls back to permutation/impurity importance if SHAP is absent.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src import load_config
from src.data_prep import feature_list

OUTDIR = "outputs"


def main():
    cfg = load_config()
    df = pd.read_csv(cfg["data"]["processed"])
    feats = [c for c in feature_list(cfg) if c in df.columns]
    econ = [c for c in cfg["features"]["economic"] if c in feats]

    X = df[feats].fillna(df[feats].median(numeric_only=True))
    y = df["ciaf"].astype(int)
    seed = cfg["modeling"]["random_seed"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          stratify=y, random_state=seed)

    model = RandomForestClassifier(n_estimators=400, min_samples_leaf=20,
                                   class_weight="balanced", n_jobs=-1,
                                   random_state=seed).fit(Xtr, ytr)

    importance = None
    method = None
    try:
        import shap
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(Xte)
        # Normalise across SHAP versions: list -> positive class;
        # 3-D array (n_samples, n_features, n_classes) -> positive class slice.
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        importance = np.abs(sv).mean(axis=0)
        importance = np.asarray(importance).ravel()
        method = "shap_mean_abs"
    except Exception as e:
        print(f"SHAP unavailable ({e}); using impurity importance.")
        importance = model.feature_importances_
        method = "impurity"

    imp = pd.Series(importance, index=feats).sort_values(ascending=False)
    econ_share = float(imp[econ].sum() / imp.sum())

    print(f"Importance method: {method}")
    print("\nTop features:")
    print(imp.head(12).round(4).to_string())
    print(f"\nEconomic-feature share of total importance: {econ_share:.1%}")
    print(f"  (economic features: {econ})")

    os.makedirs(OUTDIR, exist_ok=True)
    out = {"method": method,
           "economic_features": econ,
           "economic_importance_share": round(econ_share, 4),
           "importance": imp.round(5).to_dict()}
    with open(os.path.join(OUTDIR, "interpretation.json"), "w") as f:
        json.dump(out, f, indent=2)

    # optional plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = imp.head(12)[::-1].plot.barh(figsize=(7, 5))
        ax.set_title("Feature importance for CIAF (economic features highlighted)")
        for i, f_ in enumerate(imp.head(12)[::-1].index):
            if f_ in econ:
                ax.get_children()[i].set_color("crimson")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTDIR, "feature_importance.png"), dpi=130)
        print(f"Saved plot -> {OUTDIR}/feature_importance.png")
    except Exception as e:
        print(f"(plot skipped: {e})")
    print(f"Saved -> {OUTDIR}/interpretation.json")


if __name__ == "__main__":
    main()
