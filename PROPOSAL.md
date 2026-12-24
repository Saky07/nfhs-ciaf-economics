# Research Proposal

**Working title:** *Economics of Anthropometric Failure: Predicting and Decomposing
the Composite Index of Anthropometric Failure (CIAF) Among Indian Children Using
NFHS Microdata*

**Author:** Saksham · **Level:** Undergraduate research paper / portfolio project
**Date:** June 2026

---

## 1. Background and motivation

India carries one of the world's largest burdens of child undernutrition. Most
research and most student ML projects measure it through a *single* indicator —
usually stunting (low height-for-age). Single indicators undercount the true
burden because a child can fail on weight measures while passing on height. The
**Composite Index of Anthropometric Failure (CIAF)**, introduced by the economist
Peter Svedberg and operationalised by Nandy and colleagues, aggregates stunting,
wasting, and underweight into one measure and routinely reveals a far larger
burden (≈55% under CIAF vs ≈38% for stunting in NFHS-4).

Undernutrition is, at root, partly an economic phenomenon: it concentrates among
poorer households. The recently released **NFHS-6 (2023–24)** report foregrounds
not only nutrition but also **health-insurance penetration**, giving a fresh
economic variable to study. Yet the two literatures — (a) *interpretable ML* for
predicting undernutrition and (b) *health-economics inequality analysis*
(concentration indices, decomposition) — rarely meet in the same study.

## 2. Research questions

- **RQ1 (prediction).** How accurately can interpretable machine-learning models
  predict whether an Indian child under five suffers anthropometric failure (CIAF)
  from household, maternal, child, WASH, and **economic** characteristics?
- **RQ2 (attribution).** What share of the models' predictive power is carried by
  **economic** features (wealth index, wealth factor score, health insurance,
  maternal employment) relative to non-economic features?
- **RQ3 (inequality).** How unequally is anthropometric failure distributed across
  the household wealth gradient, as measured by the **concentration index**, and
  which factors explain most of that inequality?

## 3. Hypotheses
- **H1.** Tree-ensemble models (Random Forest, XGBoost) outperform logistic
  regression on ROC-AUC but all remain in the ≈0.70–0.82 range typical of DHS
  tabular outcomes.
- **H2.** Economic features rank among the top predictors but **maternal
  education and child age** rival or exceed wealth in SHAP importance — i.e., the
  economic gradient is real but not the whole story.
- **H3.** The concentration index for CIAF is **negative** (failure concentrated
  among the poor), consistent with the ≈ −0.16 reported for stunting in NFHS-5.

## 4. Data
- **Primary:** NFHS-5 (2019–21) **Children's Recode (KR)** microdata from the DHS
  Program / World Bank Microdata Library (unit of analysis: living children under
  five with valid anthropometry).
- **Planned extension:** re-run on **NFHS-6 (2023–24)** KR microdata once released,
  enabling a round-over-round comparison and use of expanded insurance variables.
- **Out-of-the-box demo:** synthetic KR-structured data so the repo is fully
  reproducible without a data request.

## 5. Variables

**Outcome.** CIAF = 1 if a child is stunted **or** wasted **or** underweight
(z-score < −2 SD on height-for-age, weight-for-height, or weight-for-age,
respectively); 0 otherwise. The full 6-group Nandy classification (A–F/Y) is also
retained for descriptive analysis.

**Economic features (focus).** Wealth index quintile (`v190`), wealth-index factor
score (`v191`), household health-insurance coverage (`v481`), mother currently
working (`v714`).

**Other covariates.** Mother's education (`v106`), mother's BMI/height, child age in
months (`hw1`), sex (`b4`), birth order (`bord`), birth size (`m18`), residence
urban/rural (`v025`), improved sanitation and drinking water (WASH).

## 6. Methods
1. **Outcome & feature construction** from DHS recodes; apply DHS sample weights
   for all descriptive estimates.
2. **Models:** Logistic Regression (interpretable baseline), Random Forest,
   XGBoost. Stratified k-fold CV; report ROC-AUC, PR-AUC, Brier score, calibration.
3. **Interpretation:** SHAP global + dependence plots; compute the **economic-
   feature importance share** to answer RQ2.
4. **Inequality:** wealth-ranked **concentration index** (Wagstaff / Erreygers
   correction for the binary outcome) and a brief decomposition of contributors,
   answering RQ3.

## 7. Deliverables
- Reproducible GitHub repository (this repo).
- A short paper (~3,000–5,000 words): intro, data, methods, results, equity
  discussion, limitations.
- Figures: CIAF prevalence by wealth quintile, model ROC curves, SHAP summary,
  concentration curve.

## 8. Scope, ethics, limitations
- Cross-sectional design → **associations, not causation**.
- Self-reported and anthropometric measurement error; missing z-scores excluded.
- Wealth index is an asset-based proxy, not income/consumption.
- Microdata used under DHS terms; **no raw microdata committed to the repo**.

## 9. Indicative timeline (single semester)
1. Weeks 1–2: data request + literature review.
2. Weeks 3–4: outcome/feature construction, EDA.
3. Weeks 5–7: modeling + interpretation.
4. Week 8: inequality analysis.
5. Weeks 9–10: writing, figures, repo polish.
