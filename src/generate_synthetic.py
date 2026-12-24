"""Generate synthetic data that mimics the DHS Children's Recode (KR) structure.

The point is reproducibility: anyone can clone the repo and run the full
pipeline without requesting NFHS microdata. Variable names follow DHS recode
conventions so the SAME data_prep code works on the real .DTA file.

Relationships are intentionally simple but realistic: poorer wealth, lower
maternal education, rural residence, poor WASH, smaller birth size and higher
birth order all RAISE the probability of anthropometric failure. This lets the
downstream model and the concentration index recover a sensible (negative)
wealth gradient.
"""
import numpy as np
import pandas as pd
from src import load_config


def generate(n=20000, seed=42):
    rng = np.random.default_rng(seed)

    # --- economic / household ---
    v190 = rng.integers(1, 6, n)                       # wealth quintile 1..5
    # wealth factor score correlated with quintile
    v191 = (v190 - 3) * 1.0 + rng.normal(0, 0.6, n)    # centered ~0
    v481 = rng.binomial(1, 0.10 + 0.06 * (v190 - 1), n)  # insurance rises with wealth
    v714 = rng.binomial(1, 0.30, n)                    # mother currently working

    # --- maternal ---
    # education level 0=none 1=primary 2=secondary 3=higher, rises with wealth
    edu_p = np.clip(0.15 * (v190 - 1), 0, 0.9)
    v106 = rng.binomial(3, 0.2 + edu_p, n)
    mother_height_cm = rng.normal(151, 6, n)
    mother_bmi = np.clip(rng.normal(21 + 0.3 * v190, 3, n), 13, 40)

    # --- child ---
    hw1 = rng.integers(0, 60, n)                        # age in months 0..59
    b4 = rng.integers(1, 3, n)                          # sex 1=male 2=female
    bord = rng.integers(1, 7, n)                        # birth order
    m18 = rng.integers(1, 6, n)                         # birth size 1=very large..5=very small

    # --- WASH / residence ---
    residence_rural = rng.binomial(1, np.clip(0.75 - 0.1 * (v190 - 1), 0.1, 0.9), n)
    improved_sanitation = rng.binomial(1, np.clip(0.3 + 0.13 * (v190 - 1), 0, 0.95), n)
    improved_water = rng.binomial(1, np.clip(0.5 + 0.1 * (v190 - 1), 0, 0.98), n)

    # --- latent failure risk -> anthropometric z-scores ---
    risk = (
        -0.45 * (v190 - 3)            # poorer => higher risk
        - 0.30 * v106                 # education protective
        - 0.020 * (mother_bmi - 21)
        - 0.015 * (mother_height_cm - 151)
        + 0.30 * residence_rural
        - 0.25 * improved_sanitation
        - 0.15 * improved_water
        + 0.12 * bord
        + 0.28 * (m18 - 3)            # smaller birth size => higher risk
        + 0.015 * hw1                 # older children more likely stunted
        - 0.20 * v481
        + rng.normal(0, 0.5, n)
    )

    # convert latent risk into three correlated z-scores (×100, DHS scale)
    haz = (-risk + rng.normal(0, 1.0, n)) * 100   # height-for-age
    whz = (-0.7 * risk + rng.normal(0, 1.0, n)) * 100  # weight-for-height
    waz = (-0.85 * risk + rng.normal(0, 1.0, n)) * 100  # weight-for-age

    df = pd.DataFrame({
        "caseid": np.arange(n),
        "v190": v190, "v191": v191.round(3), "v481": v481, "v714": v714,
        "v106": v106,
        "mother_height_cm": mother_height_cm.round(1),
        "mother_bmi": mother_bmi.round(1),
        "hw1": hw1, "b4": b4, "bord": bord, "m18": m18,
        "residence_rural": residence_rural,
        "improved_sanitation": improved_sanitation,
        "improved_water": improved_water,
        # DHS stores anthropometry as z*100; we keep that convention
        "hw70": haz.round(0), "hw72": whz.round(0), "hw71": waz.round(0),
        # DHS-style sample weight (here ~1); real data: v005/1e6
        "weight": 1.0,
    })

    # inject a little missingness in anthropometry, as in real data
    miss = rng.random(n) < 0.04
    df.loc[miss, ["hw70", "hw72", "hw71"]] = np.nan
    return df


if __name__ == "__main__":
    cfg = load_config()
    n = cfg["data"]["n_synthetic"]
    seed = cfg["data"]["random_seed"]
    out = cfg["data"]["synthetic_csv"]
    df = generate(n=n, seed=seed)
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} synthetic KR-style records -> {out}")
