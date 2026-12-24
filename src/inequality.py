"""Health-economics inequality: the concentration index for CIAF.

Answers RQ3: how unequally is anthropometric failure distributed across the
household wealth gradient?

Concentration index (CI):
    CI = 2 / (n * mean(y)) * sum( w_i * y_i * (R_i - 0.5) )      [weighted]
where R_i is the fractional rank of household i in the wealth distribution.
- CI < 0  => the outcome is concentrated among the POOR (expected for CIAF).
- CI in [-1, 1]. For a binary outcome we also report the Erreygers-corrected
  index E = 4 * mean * CI (the Erreygers normalisation for a 0/1 outcome, whose
  attainment range is 1). Note: 4*mean*(1-mean) is the separate Wagstaff
  normalisation denominator, not Erreygers.
"""
import json
import os
import numpy as np
import pandas as pd
from src import load_config

OUTDIR = "outputs"


def fractional_rank(values, weights):
    """Weighted fractional rank (mid-point) used in concentration indices."""
    order = np.argsort(values, kind="mergesort")
    w = weights[order]
    cum = np.cumsum(w)
    total = w.sum()
    # mid-point rank: cumulative up to i minus half of own weight
    rank_sorted = (cum - 0.5 * w) / total
    rank = np.empty_like(rank_sorted)
    rank[order] = rank_sorted
    return rank


def concentration_index(y, rank, weights):
    mu = np.average(y, weights=weights)
    ci = 2.0 / mu * np.average(y * (rank - 0.5), weights=weights)
    return ci, mu


def main():
    cfg = load_config()
    df = pd.read_csv(cfg["data"]["processed"])
    rank_var = cfg["inequality"]["rank_var"]
    if rank_var not in df.columns:
        rank_var = "v190"   # fall back to quintile

    d = df.dropna(subset=["ciaf", rank_var]).copy()
    y = d["ciaf"].astype(float).to_numpy()
    w = d["weight"].to_numpy() if "weight" in d else np.ones(len(d))

    rank = fractional_rank(d[rank_var].to_numpy().astype(float), w)
    ci, mu = concentration_index(y, rank, w)
    erreygers = 4 * mu * ci   # Erreygers correction range simplifies to 4*mu*CI

    print(f"Ranking variable: {rank_var}")
    print(f"CIAF mean (prevalence): {mu:.3f}")
    print(f"Concentration index (Wagstaff): {ci:.4f}")
    print(f"Erreygers-corrected index:      {erreygers:.4f}")
    interp = ("among the POOR" if ci < 0 else "among the RICH")
    print(f"=> Anthropometric failure is concentrated {interp}.")

    # prevalence by quintile for the concentration curve / table
    by_q = None
    if "v190" in d:
        by_q = d.groupby("v190")["ciaf"].mean().round(4)
        print("\nCIAF by wealth quintile:")
        print(by_q.to_string())

    os.makedirs(OUTDIR, exist_ok=True)
    out = {"rank_var": rank_var, "prevalence": round(float(mu), 4),
           "concentration_index": round(float(ci), 4),
           "erreygers_index": round(float(erreygers), 4),
           "concentrated_among": "poor" if ci < 0 else "rich"}
    if by_q is not None:
        out["ciaf_by_quintile"] = {int(k): float(v) for k, v in by_q.items()}
    with open(os.path.join(OUTDIR, "inequality.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {OUTDIR}/inequality.json")


if __name__ == "__main__":
    main()
