# Project To-Do — CIAF + Economics + ML

A phased checklist from data access to a published repo + paper. Tick as you go.

---

## Phase 0 — Setup (this week)
- [ ] Reply to supervisor; confirm Idea 1 (CIAF) is locked.
- [ ] Register on **The DHS Program** (dhsprogram.com/data) and request the India
      NFHS-5 datasets — approval can take a few days, so **do this first**.
- [ ] Create a **private GitHub repo**; push the scaffold (README, src/, config).
- [ ] Get the synthetic pipeline running locally end-to-end
      (`generate_synthetic → data_prep → train → interpret → inequality`).

## Phase 1 — Literature review (week 1–2)
- [ ] Read the 5 anchor papers: Nandy 2005, CNNS inequality (#18), Bangladesh ML
      (#13), CIAF review (#12), 640-districts inequality (#19).
- [ ] Import all 25 refs into Zotero/Mendeley; fix exact DOIs/pages.
- [ ] Write the review in prose (~1,000–1,500 words) ending in the **gap statement**.
- [ ] Send draft review + finalized research questions to supervisor.

## Phase 2 — Data preparation (week 3–4)
- [ ] Download the NFHS-5 **Children's Recode (KR)** `.DTA`; place in `data/raw/`.
- [ ] Switch `config.yaml` to `source: dta`; run `data_prep.py` on real data.
- [ ] Build the **binary CIAF** outcome + the 6-group classification; sanity-check
      prevalence against the literature (~48–55%).
- [ ] Apply DHS **sample weights** for all descriptive numbers.
- [ ] Finalize feature list (economic block + maternal + child + WASH); handle
      missing anthropometry and DHS flag codes.
- [ ] Produce EDA: CIAF prevalence overall + by wealth quintile, by region.

## Phase 3 — Modeling (week 5–7)
- [ ] Train Logistic Regression, Random Forest, XGBoost with stratified CV.
- [ ] Report ROC-AUC, PR-AUC, Brier, calibration; build the model-comparison table.
- [ ] Run **SHAP**; produce the summary plot and the **economic-feature share**.
- [ ] Check robustness (different seeds, feature subsets).

## Phase 4 — Inequality analysis (week 8)
- [ ] Compute the **concentration index** (Wagstaff + Erreygers) for CIAF.
- [ ] Plot the concentration curve; tabulate CIAF by wealth quintile.
- [ ] (Optional) Wagstaff/Fairlie **decomposition** of the rich–poor gap.

## Phase 5 — Writing & repo polish (week 9–10)
- [ ] Draft paper: Intro, Data, Methods, Results, Equity discussion, Limitations.
- [ ] Pre-empt CIAF critiques (severity weighting, overweight/double burden,
      growth-standard sensitivity); state your growth standard.
- [ ] Add final figures to `docs/`; write a results section in the README.
- [ ] Clean code, add docstrings, freeze `requirements.txt`, confirm
      `.gitignore` excludes raw microdata.
- [ ] Make the GitHub repo **public**; add license + data-citation note.
- [ ] Final read-through / share with supervisor.

## Optional stretch (only if core is done)
- [ ] Extended CIAF (eCIAF) with overweight categories — the double-burden angle.
- [ ] Re-run on **NFHS-6** microdata once released → round-over-round comparison.

---

### Guardrails
- **Don't** commit raw DHS microdata to GitHub (terms of use).
- **Don't** make causal claims — data is cross-sectional; say "associated with".
- **Don't** start over on NFHS-6 microdata — it isn't public yet; NFHS-5 is the base.
- **Do** lock scope: core first, at most one stretch goal.
