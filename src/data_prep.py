"""Construct the CIAF outcome and the analytic feature matrix.

Works on either the synthetic CSV or a real DHS Children's Recode (.DTA).

DHS anthropometry variables (KR file), all stored as the z-score x100:
    hw70 = height-for-age   (stunting)
    hw72 = weight-for-height (wasting)
    hw71 = weight-for-age   (underweight)
Flag/implausible codes (>= 9996) are treated as missing.

For a real KR file, several model features are NOT stored under the names the
pipeline uses (they are derived). `derive_dhs_features` builds them from the
standard recode variables; see the mapping there. If a real codebook differs,
adjust that mapping. `require_features` then fails loudly if anything is missing,
rather than silently dropping features.
"""
import os
import numpy as np
import pandas as pd
from src import load_config

ANTHRO = ["hw70", "hw72", "hw71"]   # HAZ, WHZ, WAZ (x100)

# ---- "improved" source code sets (DHS/JMP-style). VERIFY against the NFHS-5
# codebook before reporting real results; code lists vary slightly by survey. ----
IMPROVED_WATER_CODES = {11, 12, 13, 14, 21, 31, 41, 51, 61, 62, 71, 72, 73}
IMPROVED_SANITATION_CODES = {11, 12, 13, 14, 15, 21, 22, 41}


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
    """Convert x100 z-scores to real z; set DHS flag/implausible codes to NaN."""
    for c in ANTHRO:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c] >= 9996, c] = np.nan   # 9996/9997/9998 flagged/implausible
        df[c] = df[c] / 100.0
    return df


def derive_dhs_features(df):
    """Derive model feature columns from standard DHS KR recode variables.

    No-op for any column that already exists (e.g. the synthetic data already
    ships these names). Only runs the mapping for a real KR file.
    """
    def num(col):
        return pd.to_numeric(df[col], errors="coerce")

    # residence: v025 (1 urban, 2 rural)
    if "residence_rural" not in df and "v025" in df:
        df["residence_rural"] = (num("v025") == 2).astype(float)

    # mother's BMI: v445, 2 implied decimals; 9998/9999 = flagged/missing
    if "mother_bmi" not in df and "v445" in df:
        b = num("v445")
        b = b.where(b < 6000)        # drop flagged/implausible
        df["mother_bmi"] = b / 100.0

    # mother's height (cm): v438, 1 implied decimal; >=9994 special/missing
    if "mother_height_cm" not in df and "v438" in df:
        h = num("v438")
        h = h.where(h < 9990)
        df["mother_height_cm"] = h / 10.0

    # improved sanitation: derived from v116 (toilet facility type)
    if "improved_sanitation" not in df and "v116" in df:
        s = num("v116")
        df["improved_sanitation"] = s.isin(IMPROVED_SANITATION_CODES).astype(float)
        df.loc[s.isna(), "improved_sanitation"] = np.nan

    # improved drinking water: derived from v113 (water source)
    if "improved_water" not in df and "v113" in df:
        w = num("v113")
        df["improved_water"] = w.isin(IMPROVED_WATER_CODES).astype(float)
        df.loc[w.isna(), "improved_water"] = np.nan

    # DHS survey weight: v005 has 6 implied decimals
    if "weight" not in df and "v005" in df:
        df["weight"] = num("v005") / 1e6

    # size at birth m18: 8 (don't know) / 9 (missing) -> NaN
    if "m18" in df:
        m = num("m18")
        df["m18"] = m.where(m.between(1, 5))

    return df


def build_ciaf(df, z=-2.0):
    """Binary CIAF + Nandy classification.

    A child must have ALL THREE z-scores to be classified. If any is missing,
    stunted/wasted/underweight and ciaf are set to NA (and later dropped) — a
    child with missing anthropometry is NOT assumed to be a non-failure.
    """
    haz, whz, waz = df["hw70"], df["hw72"], df["hw71"]

    st = (haz < z).where(haz.notna()).astype("Int64")
    wa = (whz < z).where(whz.notna()).astype("Int64")
    uw = (waz < z).where(waz.notna()).astype("Int64")
    df["stunted"], df["wasted"], df["underweight"] = st, wa, uw

    all_present = haz.notna() & whz.notna() & waz.notna()
    anyfail = ((haz < z) | (whz < z) | (waz < z)).astype("Int64")
    anyfail[~all_present] = pd.NA
    df["ciaf"] = anyfail

    def group(row):
        s, w, u = row["stunted"], row["wasted"], row["underweight"]
        if pd.isna(s) or pd.isna(w) or pd.isna(u):
            return np.nan
        s, w, u = int(s), int(w), int(u)
        if not s and not w and not u: return "A"   # no failure
        if not s and w and not u:     return "B"   # wasting only
        if not s and w and u:         return "C"   # wasting + underweight
        if s and w and u:             return "D"   # stunting + wasting + underweight
        if s and not w and u:         return "E"   # stunting + underweight
        if s and not w and not u:     return "F"   # stunting only
        if not s and not w and u:     return "Y"   # underweight only
        return "Z"   # stunting + wasting, no underweight (rare residual)
    df["ciaf_group"] = df.apply(group, axis=1)
    return df


def feature_list(cfg):
    f = cfg["features"]
    return f["economic"] + f["maternal"] + f["child"] + f["wash"]


def require_features(df, feats):
    """Fail loudly if any expected feature is absent (avoids silent dropping)."""
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise SystemExit(
            "Missing expected feature columns: " + ", ".join(missing) +
            "\nFor real DHS data, extend derive_dhs_features() to build them "
            "from the correct recode variables.")


def main():
    cfg = load_config()
    df = load_raw(cfg)
    df = clean_anthro(df)
    df = derive_dhs_features(df)
    df = build_ciaf(df, z=cfg["target"]["z_threshold"])

    feats = feature_list(cfg)
    require_features(df, feats)

    keep = feats + ["ciaf", "ciaf_group", "stunted", "wasted", "underweight"]
    if "weight" in df.columns:
        keep.append("weight")
    if cfg["inequality"]["rank_var"] not in keep:
        keep.append(cfg["inequality"]["rank_var"])

    out = df[[c for c in keep if c in df.columns]].copy()
    n_before = len(out)
    out = out.dropna(subset=["ciaf"])              # drop children without a defined outcome
    out["ciaf"] = out["ciaf"].astype(int)
    dropped = n_before - len(out)

    print(f"Rows with undefined CIAF dropped (missing anthropometry): {dropped:,}")
    print(f"Analytic sample: {len(out):,} children")
    print(f"CIAF prevalence: {out['ciaf'].mean():.1%}")
    print("Single-indicator prevalence (measured children):")
    for c in ["stunted", "wasted", "underweight"]:
        print(f"  {c:12s}: {out[c].dropna().mean():.1%}")
    if "v190" in out:
        print("CIAF by wealth quintile (v190):")
        print(out.groupby("v190")["ciaf"].mean().round(3).to_string())

    os.makedirs(os.path.dirname(cfg["data"]["processed"]), exist_ok=True)
    out.to_csv(cfg["data"]["processed"], index=False)
    print(f"Saved -> {cfg['data']['processed']}")


if __name__ == "__main__":
    main()
