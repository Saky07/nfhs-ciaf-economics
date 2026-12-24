"""Generate figures and a self-contained HTML results report.

Run AFTER data_prep / train / interpret / inequality. Produces:
  outputs/fig_ciaf_by_wealth.png
  outputs/fig_roc_curves.png
  outputs/fig_concentration_curve.png
  outputs/fig_feature_importance.png
  outputs/report.html   (charts embedded as base64; opens anywhere)

The report is clearly labelled as a DEMONSTRATION on synthetic data until the
real NFHS microdata is substituted.
"""
import base64
import io
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

from src import load_config
from src.data_prep import feature_list
from src.train import get_models
from src.inequality import fractional_rank

OUT = "outputs"
ECON_LABELS = {
    "v190": "Wealth quintile", "v191": "Wealth score",
    "v481": "Health insurance", "v714": "Mother employed",
    "v106": "Mother education", "mother_bmi": "Mother BMI",
    "mother_height_cm": "Mother height", "hw1": "Child age (months)",
    "b4": "Child sex", "bord": "Birth order", "m18": "Birth size",
    "improved_sanitation": "Improved sanitation",
    "improved_water": "Improved water", "residence_rural": "Rural residence",
}

DATA_IS_SYNTHETIC = True  # flipped automatically from config below


def nice(name):
    return ECON_LABELS.get(name, name)


def savefig(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def chart_ciaf_by_wealth(df):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    g = df.groupby("v190")["ciaf"].mean() * 100
    ax.bar(g.index, g.values, color="#c0392b")
    ax.set_xlabel("Wealth quintile (1 = poorest, 5 = richest)")
    ax.set_ylabel("CIAF prevalence (%)")
    ax.set_title("Child anthropometric failure by household wealth")
    for x, y in zip(g.index, g.values):
        ax.text(x, y + 1, f"{y:.0f}%", ha="center", fontsize=9)
    ax.set_ylim(0, max(g.values) * 1.18)
    return savefig(fig, f"{OUT}/fig_ciaf_by_wealth.png")


def chart_roc(df, cfg):
    feats = [c for c in feature_list(cfg) if c in df.columns]
    X = df[feats]                       # imputation happens inside each Pipeline
    y = df["ciaf"].astype(int)
    seed = cfg["modeling"]["random_seed"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y,
                                          random_state=seed)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    aucs = {}
    for name, model in get_models(seed).items():
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, p)
        auc = roc_auc_score(yte, p)
        aucs[name] = auc
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — CIAF prediction")
    ax.legend(loc="lower right", fontsize=8)
    return savefig(fig, f"{OUT}/fig_roc_curves.png"), aucs


def chart_concentration(df, cfg):
    rank_var = cfg["inequality"]["rank_var"]
    rank_var = rank_var if rank_var in df.columns else "v190"
    d = df.dropna(subset=["ciaf", rank_var]).copy()
    w = d["weight"].to_numpy() if "weight" in d else np.ones(len(d))
    r = fractional_rank(d[rank_var].to_numpy().astype(float), w)
    order = np.argsort(r)
    y = d["ciaf"].to_numpy()[order]
    ww = w[order]
    cum_pop = np.cumsum(ww) / ww.sum()
    cum_ciaf = np.cumsum(y * ww) / (y * ww).sum()
    cum_pop = np.insert(cum_pop, 0, 0)
    cum_ciaf = np.insert(cum_ciaf, 0, 0)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot(cum_pop, cum_ciaf, color="#c0392b", label="Concentration curve")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Line of equality")
    ax.fill_between(cum_pop, cum_ciaf, cum_pop, color="#c0392b", alpha=0.12)
    ax.set_xlabel("Cumulative share of children (poorest → richest)")
    ax.set_ylabel("Cumulative share of anthropometric failure")
    ax.set_title("Concentration curve for CIAF")
    ax.legend(loc="upper left", fontsize=8)
    return savefig(fig, f"{OUT}/fig_concentration_curve.png")


def chart_importance(interp, cfg):
    imp = pd.Series(interp["importance"]).sort_values(ascending=True).tail(12)
    econ = set(cfg["features"]["economic"])
    colors = ["#c0392b" if k in econ else "#34495e" for k in imp.index]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.barh([nice(k) for k in imp.index], imp.values, color=colors)
    ax.set_xlabel(f"Importance ({interp['method']})")
    ax.set_title("Top predictors of CIAF (economic in red)")
    return savefig(fig, f"{OUT}/fig_feature_importance.png")


def main():
    cfg = load_config()
    synthetic = cfg["data"]["source"] == "synthetic"
    df = pd.read_csv(cfg["data"]["processed"])
    metrics = json.load(open(f"{OUT}/metrics.json"))
    interp = json.load(open(f"{OUT}/interpretation.json"))
    ineq = json.load(open(f"{OUT}/inequality.json"))

    b_wealth = chart_ciaf_by_wealth(df)
    b_roc, aucs = chart_roc(df, cfg)
    b_conc = chart_concentration(df, cfg)
    b_imp = chart_importance(interp, cfg)

    prev = metrics["prevalence"] * 100
    econ_share = interp["economic_importance_share"] * 100
    ci = ineq["concentration_index"]
    if ci < 0:
        ineq_dir = ("lies above the line of equality, meaning anthropometric "
                    "failure is disproportionately borne by poorer households")
        ineq_tail = "a negative value confirms failure is concentrated among the poor"
    elif ci > 0:
        ineq_dir = ("lies below the line of equality, meaning anthropometric "
                    "failure is disproportionately borne by richer households")
        ineq_tail = "a positive value indicates failure is concentrated among the better-off"
    else:
        ineq_dir = "tracks the line of equality"
        ineq_tail = "a value near zero indicates little socioeconomic inequality"

    rows = "".join(
        f"<tr><td>{k}</td><td>{v['cv_roc_auc']:.3f}</td>"
        f"<td>{v['test_roc_auc']:.3f}</td><td>{v['test_pr_auc']:.3f}</td>"
        f"<td>{v['test_brier']:.3f}</td></tr>"
        for k, v in metrics["results"].items()
    )

    banner = (
        '<div class="banner">DEMONSTRATION RUN ON SYNTHETIC DATA — '
        'these numbers are placeholders generated by a simulator. Once the real '
        'NFHS-5 microdata is added, the identical pipeline reproduces this report '
        'with genuine results.</div>' if synthetic else ''
    )

    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>CIAF Project — Results Report</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;
   max-width:900px;margin:0 auto;padding:28px;color:#1a1a1a;line-height:1.55}}
 h1{{font-size:24px;margin-bottom:2px}} h2{{font-size:18px;margin-top:34px;
   border-bottom:2px solid #eee;padding-bottom:4px}}
 .sub{{color:#666;margin-top:0}}
 .banner{{background:#fff4e5;border:1px solid #f0a500;border-radius:8px;
   padding:12px 14px;font-size:13px;margin:16px 0;color:#7a4d00}}
 .cards{{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}}
 .card{{flex:1;min-width:150px;background:#f7f7f9;border-radius:10px;padding:14px}}
 .card .n{{font-size:26px;font-weight:700;color:#c0392b}}
 .card .l{{font-size:12px;color:#555}}
 img{{max-width:100%;border:1px solid #eee;border-radius:8px;margin:8px 0}}
 table{{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}}
 th,td{{border:1px solid #ddd;padding:7px 9px;text-align:left}}
 th{{background:#f0f0f3}} .row{{display:flex;gap:16px;flex-wrap:wrap}}
 .row>div{{flex:1;min-width:300px}} .foot{{color:#888;font-size:12px;margin-top:30px}}
</style></head><body>
<h1>Predicting Child Anthropometric Failure (CIAF) in India</h1>
<p class="sub">An economic-determinants, interpretable-ML analysis of NFHS microdata</p>
{banner}

<div class="cards">
 <div class="card"><div class="n">{prev:.0f}%</div><div class="l">CIAF prevalence (any anthropometric failure)</div></div>
 <div class="card"><div class="n">{max(aucs.values()):.2f}</div><div class="l">Best model ROC-AUC</div></div>
 <div class="card"><div class="n">{econ_share:.0f}%</div><div class="l">Share of predictive importance from economic features</div></div>
 <div class="card"><div class="n">{ci:+.2f}</div><div class="l">Concentration index (negative = failure concentrated among the poor)</div></div>
</div>

<h2>1. How undernutrition tracks household wealth</h2>
<p>CIAF prevalence falls steeply as household wealth rises — the core motivation
for an economics-focused analysis.</p>
<img src="data:image/png;base64,{b_wealth}">

<h2>2. Can we predict which children fail? (model comparison)</h2>
<p>Three interpretable models are trained to predict the binary CIAF outcome and
compared on held-out children.</p>
<table><tr><th>Model</th><th>CV ROC-AUC</th><th>Test ROC-AUC</th>
<th>Test PR-AUC</th><th>Test Brier</th></tr>{rows}</table>
<img src="data:image/png;base64,{b_roc}">

<h2>3. What drives the predictions? (interpretation)</h2>
<div class="row">
 <div><img src="data:image/png;base64,{b_imp}"></div>
 <div><p>Feature importance ({interp['method']}). Economic features are shown in
   red; together they account for about <b>{econ_share:.0f}%</b> of the model's
   total predictive importance, answering the research question of how far child
   undernutrition is an economic phenomenon.</p></div>
</div>

<h2>4. How unequal is the burden? (health economics)</h2>
<div class="row">
 <div><img src="data:image/png;base64,{b_conc}"></div>
 <div><p>The concentration curve {ineq_dir}. The
   concentration index is <b>{ci:+.3f}</b> (Erreygers-corrected
   {ineq['erreygers_index']:+.3f}); {ineq_tail}.</p></div>
</div>

<p class="foot">Outcome: CIAF (stunting OR wasting OR underweight, z &lt; -2 SD).
Data source: {'synthetic simulator' if synthetic else cfg['data']['dta_path']}.
Analysis is cross-sectional — results are associations, not causal effects.</p>
</body></html>"""

    with open(f"{OUT}/report.html", "w") as f:
        f.write(html)
    print(f"Wrote {OUT}/report.html and 4 figures.")
    print(f"  CIAF prevalence: {prev:.1f}%  | best AUC: {max(aucs.values()):.3f}"
          f"  | econ share: {econ_share:.1f}%  | CI: {ci:+.3f}")


if __name__ == "__main__":
    main()
