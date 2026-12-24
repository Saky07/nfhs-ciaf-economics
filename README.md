# Predicting Child Anthropometric Failure in India — An Economic-Determinants Approach

An interpretable machine-learning pipeline that predicts the **Composite Index of
Anthropometric Failure (CIAF)** in Indian children under five from household,
maternal, and **economic** characteristics, and quantifies how unequally that
failure is distributed across the household wealth gradient.

The model is built to train on **National Family Health Survey (NFHS-5, 2019–21)**
microdata, with a planned extension to **NFHS-6 (2023–24)** once its unit-level
data is released.

> **Why this is different from a standard "predict stunting" project.**
> 1. The outcome is **CIAF** — a composite of stunting, wasting, and underweight
>    (proposed by the economist Peter Svedberg, operationalised by Nandy et al.) —
>    not a single indicator, so it captures children any single measure would miss.
> 2. Economics is treated as a first-class feature set: wealth quintile, the
>    wealth-index factor score, health-insurance coverage, and maternal employment.
> 3. It goes beyond prediction: **SHAP** attributes the model's decisions to
>    economic vs. non-economic drivers, and a health-economics **concentration
>    index** measures socioeconomic inequality in anthropometric failure.

---

## Data

This repository contains **code only — no survey data is included.**

- **Training data:** NFHS-5 (2019–21) **Children's Recode (KR)** microdata from
  The DHS Program. DHS terms of use **prohibit redistributing the microdata**, so
  it is not committed here. Obtain it (free, after registration/approval) from:
  - The DHS Program — https://dhsprogram.com/data/
  - World Bank Microdata Library — https://microdata.worldbank.org/index.php/catalog/4482

  Place the `.DTA` file at `data/raw/` and set its path in `config.yaml`.

- **NFHS-6 (2023–24):** a round-over-round extension is planned. As of now the
  NFHS-6 fact sheets are public but the **unit-level microdata has not been
  released yet**, so the NFHS-6 run is **pending the release of NFHS-6 microdata**.

- **Status / results:** the NFHS-5 data request has been **submitted to the DHS
  Program and is awaiting approval**; the microdata is not yet in hand, so the
  pipeline has **not yet been run on real data** and this repository currently
  publishes the **method, not results**. Once DHS access is granted, the pipeline
  will be run on the NFHS-5 Children's Recode and the aggregate outputs (metrics
  table, SHAP importance, concentration index — not the microdata) will be added
  here. The NFHS-6 extension remains pending the release of NFHS-6 microdata.

> A small synthetic data generator (`src/generate_synthetic.py`) is included **only
> as a smoke test** so the pipeline can be executed without the restricted data. It
> produces random, simulated records — it is **not** real data and its output must
> never be reported as results. Generated data and all run outputs are git-ignored.

---

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| Outcome + features | `src/data_prep.py` | Builds binary **CIAF** (stunting/wasting/underweight, z < −2 SD) and the Nandy classification (A–F, Y, plus a rare residual); derives features from real DHS recode variables; drops children with missing anthropometry |
| Modeling | `src/train.py` | Logistic Regression, Random Forest, XGBoost with stratified CV; ROC-AUC, PR-AUC, Brier |
| Interpretation | `src/interpret.py` | SHAP global importance + the **economic-feature share** of predictive power |
| Inequality | `src/inequality.py` | Wagstaff / Erreygers **concentration index** for CIAF |
| Report | `src/make_report.py` | Figures + a self-contained HTML results report |

---

## Usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**On real NFHS-5 data** (after you have obtained the KR `.DTA`):
```bash
# edit config.yaml:  data.source: dta   and   data.dta_path: data/raw/<file>.DTA
python -m src.data_prep
python -m src.train
python -m src.interpret
python -m src.inequality
python -m src.make_report
```

**Smoke test only** (no download; synthetic, not real results):
```bash
python -m src.generate_synthetic   # writes a throwaway simulated file (git-ignored)
python -m src.data_prep && python -m src.train && python -m src.interpret \
  && python -m src.inequality && python -m src.make_report
```

Switching between the two is a one-line change in `config.yaml` (`data.source`).

---

## Repository layout

```
nfhs-ciaf-economics/
├── README.md
├── PROPOSAL.md                 # research proposal
├── LITERATURE_REVIEW.md        # literature review
├── LIT_REVIEW_AND_FEASIBILITY.md
├── ANNOTATED_BIBLIOGRAPHY.md
├── requirements.txt
├── config.yaml
├── .gitignore                  # excludes all data and run outputs
├── data/                       # (empty) place NFHS .DTA here locally
└── src/
    ├── data_prep.py
    ├── train.py
    ├── interpret.py
    ├── inequality.py
    ├── make_report.py
    └── generate_synthetic.py   # smoke-test data only
```

## Notes
- Analysis is **cross-sectional**: results are associations, not causal effects.
- Children with missing/flagged anthropometry are **dropped** (not assumed to be
  non-failures); all three z-scores are required to classify a child.
- Descriptive prevalence and the concentration index are **weighted** by the DHS
  sample weight (`v005/1e6`); the predictive models are trained unweighted (a
  modelling choice, not a population estimate). Survey design (clusters/strata)
  is not used for standard errors.
- The `improved_sanitation` / `improved_water` derivations use standard code
  sets that should be **verified against the NFHS-5 codebook** before reporting.
- CIAF has known limitations (equal weighting of failure types; does not capture
  overweight / the double burden; prevalence depends on the growth standard used —
  this project uses WHO 2006).

## License
Code: MIT (see `LICENSE`). Data: governed by DHS Program terms — not included.

## Data citation
IIPS & ICF. *National Family Health Survey (NFHS-5), India, 2019–21.* Mumbai:
International Institute for Population Sciences.
