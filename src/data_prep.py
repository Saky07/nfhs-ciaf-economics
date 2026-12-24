"""Construct the CIAF outcome and the analytic feature matrix.

Works on either the synthetic CSV or a real DHS Children's Recode (.DTA).
DHS anthropometry variables (KR file):
    hw70 = height-for-age z-score (x100)
    hw72 = weight-for-height z-score (x100)
    hw71 = weight-for-age z-score (x100)
Flag/missing codes in real data are >= 9996; we treat those as missing.
"""
import os
import numpy as np
import pandas as pd
from src import load_config

ANTHRO = ["hw70", "hw72", "hw71"]   # HAZ, WHZ, WAZ (x100)


def load_raw(cfg):
    src = cfg["data"]["source"]
    if src == "synthetic":
        return pd.read_csv(cfg["data"]["synthetic_csv"])
    elif src == "dta":
        try:
            import pyreadstat
        except ImportError as e:
            raise SystemExit("Install pyreadstat to read .DTA files") from e
        df, _ = pyreadstat.read_dta(cfg["data"]["dta_path"])
        return df
    raise ValueError(f"Unknown data.source: {src}")


def clean_anthro(df):
    """Convert x100 z-scores to real z, set DHS flag codes to NaN."""
    for c in ANTHRO:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] >= 9996, c] = np.nan   # DHS missing/flagged codes
        df[c] = df[c] / 100.0
    return df


def build_ciaf(df, z=-2.0):
    """Binary CIAF + Nandy 6-group classification.

    stunted   = HAZ < z   (hw70)
    wasted    = WHZ < z   (hw72)
    underwt   = WAZ < z   (hw71)
    """
    stunted = df["hw70"] < z
    wasted = df["hw72"] < z
    underwt = df["hw71"] < z

    df["stunted"] = stunted.astype("Int64")
    df["wasted"] = wasted.astype("Int64")
    df["underweight"] = underwt.astype("Int64")

    # binary CIAF: any anthropometric failure
    df["ciaf"] = ((stunted | wasted | underwt)).astype("Int64")

    # Nandy groups (A no failure; B wasting; C wasting+underwt;
    # D wasting+stunting+underwt; E stunting+underwt; F stunting; Y underwt only)
    def group(row):
        s, w, u = row["stunted"], row["wasted"], row["underweight"]
        if pd.isna(s) or pd.isna(w) or pd.isna(u):
            return np.nan
        s, w, u = int(s), int(w), int(u)
        if not s and not w and not u: return "A"
        if not s and w and not u:     return "B"
        if not s and w and u:         return "C"
        if s and w and u:             return "D"
        if s and not w and u:         return "E"
        if s and not w and not u:     return "F"
        if not s and not w and u:     return "Y"
        return "Z"  # stunting+wasting, no underweight (rare)
    df["ciaf_group"] = df.apply(group, axis=1)
    return df


def feature_list(cfg):
    f = cfg["features"]
    return f["economic"] + f["maternal"] + f["child"] + f["wash"]


def main():
    cfg = load_config()
    df = load_raw(cfg)
    df = clean_anthro(df)
    df = build_ciaf(df, z=cfg["target"]["z_threshold"])

    feats = feature_list(cfg)
    keep = feats + ["ciaf", "ciaf_group", "stunted", "wasted", "underweight"]
    if "weight" in df.columns:
        keep.append("weight")
    if cfg["inequality"]["rank_var"] not in keep:
        keep.append(cfg["inequality"]["rank_var"])

    out = df[[c for c in keep if c in df.columns]].copy()
    out = out.dropna(subset=["ciaf"])              # need a defined outcome

    os.makedirs(os.path.dirname(cfg["data"]["processed"]), exist_ok=True)
    out.to_csv(cfg["data"]["processed"], index=False)

    n = len(out)
    prev = out["ciaf"].mean()
    print(f"Analytic sample: {n:,} children")
    print(f"CIAF prevalence: {prev:.1%}")
    print("Single-indicator prevalence:")
    for c in ["stunted", "wasted", "underweight"]:
        print(f"  {c:12s}: {out[c].mean():.1%}")
    print("CIAF by wealth quintile (v190):")
    if "v190" in out:
        print(out.groupby("v190")["ciaf"].mean().round(3).to_string())
    print(f"Saved -> {cfg['data']['processed']}")


if __name__ == "__main__":
    main()
