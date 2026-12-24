# CIAF Project — Literature Review & Feasibility Memo

*Prepared for supervisor review · June 2026*

This memo (1) reviews the literature relevant to predicting child anthropometric
failure with an economics lens, (2) surfaces adjacent angles worth folding in or
keeping out of scope, and (3) gives an honest feasibility assessment for an
undergraduate project published as a reproducible GitHub repo.

---

## 1. Literature review

### 1.1 The CIAF measure: origins and structure

The Composite Index of Anthropometric Failure (CIAF) was proposed by the
economist **Peter Svedberg (2000)** and operationalised by **Nandy et al.
(2005)**, who added a seventh group (Y). It classifies each under-five child into
mutually exclusive groups: **A** no failure; **B** wasting only; **C** wasting +
underweight; **D** wasting + stunting + underweight; **E** stunting + underweight;
**F** stunting only; **Y** underweight only. The binary CIAF — *any* failure
(B–Y) — is the headline outcome. Its appeal is coverage: a single child can fail
on one dimension while passing others, so single indicators undercount the true
burden.

Empirically the gap is large. In Indian data CIAF prevalence sits around **48–55%**
of under-fives, versus ~35–38% for stunting alone. A recent state-of-the-art
review (Frontiers in Nutrition, 2025) confirms CIAF is now widely applied across
low- and middle-income countries in Africa, Asia, and Europe.

### 1.2 Known critiques of CIAF (you should pre-empt these)

The literature is not uncritical, and naming these in your paper signals maturity:

- **No severity / relative weighting.** CIAF treats all failure as equal and
  doesn't show how much stunting vs. wasting vs. underweight each contributes.
  Bose et al. (2010) proposed separate Stunting/Underweight/Wasting indices to
  address this.
- **Weight-for-age ambiguity.** Underweight (a CIAF component) doesn't separate
  acute from chronic undernutrition, so the composite blurs timing.
- **Misses overweight / the double burden.** Standard CIAF ignores overweight
  children, underestimating malnutrition where over- and under-nutrition coexist.
  This motivated the **extended CIAF (eCIAF)**, which adds **G** (stunted +
  overweight) and **H** (overweight) categories.
- **Standard-dependence.** Prevalence shifts sharply with the growth reference: a
  2025 NFHS-5 study found "no failure" at ~50% under WHO 2006 standards vs ~74%
  under 2019 Indian growth references — so state your standard explicitly.

### 1.3 Determinants of anthropometric failure in India (NFHS-5)

Multiple 2023–2026 studies using NFHS-5 (samples of ~178,000–197,000 under-fives)
apply binary logistic regression and report adjusted odds ratios. Consistent
findings: failure is higher with **higher birth order, low maternal BMI and
education, poor sanitation, rural residence, lower wealth, and child anaemia**;
regional burden is highest in the **West, East, and Central** zones (>53%). These
give you a strong, pre-validated feature set and expected directions of effect.

### 1.4 Machine learning for child undernutrition

A fast-growing strand applies tree ensembles + explainable AI to DHS/NFHS data.
**XGBoost and gradient boosting** are the usual top performers (reported accuracy
up to ~88%, ROC-AUC ≈0.80 for stunting). **SHAP** is the standard interpretation
tool, repeatedly surfacing maternal education, household wealth, birth size,
maternal BMI, sanitation, anaemia, and child age as dominant features. Newer work
adds **spatial ML** (district correlates), **satellite/environmental** features,
and unified relevance frameworks (e.g. RISE, 2025). Crucially, **almost all of
this work targets single indicators (usually stunting), not CIAF** — that is your
opening.

### 1.5 Health-economics inequality

A parallel literature measures *how unequally* failure is distributed by wealth.
The **concentration index** for stunting in India is about **−0.165** (failure
concentrated among the poor), steepest in the East/North-East. Studies using the
**Comprehensive National Nutrition Survey (2016–18)** apply **Wagstaff and Fairlie
decomposition** to the rich–poor gap in CIAF (≈48% prevalence) and find **maternal
characteristics — especially education — contribute the most**, followed by
sanitation. This strand is economically rigorous but rarely uses predictive ML.

### 1.6 The gap your project fills

Three observations define the niche:
1. **Outcome:** ML undernutrition studies overwhelmingly predict stunting; CIAF is
   rarely the ML target.
2. **Economics as a feature set, not an afterthought:** wealth + the wealth factor
   score + NFHS-6's new **health-insurance** variable + **maternal employment**,
   treated as a coherent economic block.
3. **Two methods in one study:** interpretable prediction (SHAP) *plus* health-
   economics inequality (concentration index + decomposition). These almost never
   appear together.

Uniting them lets you answer not just *who* fails, but *how much of it is
economic* and *how unequally it is distributed* — defensible and genuinely
under-occupied at undergraduate level.

---

## 2. Other aspects / angles you could add (ranked by effort)

**Low effort, high payoff**
- **NFHS-5 baseline now, NFHS-6 comparison later.** Build on NFHS-5 immediately;
  re-run on NFHS-6 microdata when released for a round-over-round change story.
- **Concentration index + simple decomposition.** Already a core part of the plan;
  the Wagstaff decomposition adds the "why" with modest extra code.

**Medium effort, strong distinctiveness**
- **Extended CIAF (eCIAF) for the double burden.** Add overweight categories (G,
  H) so you capture over- *and* under-nutrition — very current and directly
  answers a known CIAF critique.
- **Economic-inclusion index.** Combine insurance + woman's bank account + asset/
  land ownership + earnings control into a composite economic-inclusion predictor.
  More original than wealth alone and ties to a clear economics theme.

**Higher effort / optional stretch**
- **Spatial layer.** District-level mapping of predicted failure (needs shapefiles)
  — great visuals, more data wrangling.
- **CIAF + anaemia.** A modified index adding anaemia as a fourth failure form;
  richer but adds biomarker-data complexity.

**Recommendation:** core = binary CIAF prediction (LR / RF / XGBoost) + SHAP +
concentration index. One stretch goal — I'd pick **eCIAF (double burden)** *or*
the **economic-inclusion index**, not both, for an undergrad timeline.

---

## 3. Feasibility assessment

### 3.1 Data — the main scheduling constraint
- **NFHS-6 microdata is NOT yet public.** Only the fact sheets/summary were
  released (29 May 2026); unit-level data typically follows months later via the
  DHS Program. **Do not block your project on it.**
- **NFHS-5 (2019–21) microdata IS available** through the DHS Program and the World
  Bank Microdata Library after free registration/approval. **Build on NFHS-5 now**,
  and treat NFHS-6 as a planned extension. This is the single most important
  planning decision.

### 3.2 Sample and outcome — favourable for ML
- Children's Recode gives **~180,000–197,000 under-fives** with anthropometry —
  ample for ML and stable estimates.
- CIAF prevalence ≈**50%**, so the classes are roughly balanced — **no severe
  class-imbalance problem** (unlike rare outcomes such as mortality). Simplifies
  modelling and metric choice.
- All required features (wealth index v190/v191, insurance, maternal employment/
  education, anthropometry hw70/71/72, WASH, birth order/size) are **standard DHS
  recode variables** present across rounds.

### 3.3 Methods — within undergraduate reach
- **Prediction (LR, Random Forest, XGBoost) + SHAP:** standard, heavily documented,
  runs on a laptop in minutes. **Low difficulty.**
- **Concentration index:** a closed-form weighted formula (already implemented in
  the repo). **Low–medium difficulty.**
- **Wagstaff/Fairlie decomposition:** the most demanding piece; medium difficulty,
  optional. Causal claims are **out of scope** (cross-sectional data) — frame
  everything as association/prediction.

### 3.4 Reproducibility & ethics
- Pipeline already runs end-to-end on synthetic data, so the repo is reproducible
  before any data request clears.
- **Do not commit raw DHS microdata** to GitHub (terms of use); `.gitignore` handles
  this. Cite IIPS/ICF as data source.

### 3.5 Risk register
| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| NFHS-6 microdata delayed | High | Use NFHS-5 now; NFHS-6 is an extension, not a dependency |
| DHS access approval lag | Medium | Apply early; synthetic pipeline lets you build meanwhile |
| Reviewer raises CIAF critiques | Medium | Pre-empt (sec. 1.2); state growth standard; consider eCIAF |
| Scope creep from add-ons | Medium | Lock core; allow at most one stretch goal |
| Over-claiming causality | Low | Frame as predictive/associational throughout |

### 3.6 Verdict
**Feasible and well-scoped for an undergraduate semester.** The core is low-risk
and already prototyped; the data path is clear (NFHS-5 now); the niche (CIAF +
economics + inequality) is real and defensible. The only genuine constraint is
NFHS-6 microdata timing, which the NFHS-5-first plan removes.

---

## References (verify formatting to your citation style)

- Svedberg, P. (2000). *Poverty and Undernutrition.* Oxford University Press.
- Nandy, S. et al. (2005). Poverty, child undernutrition and morbidity: new evidence from India. *Bulletin of the WHO.*
- CIAF — state-of-the-art review across LMICs (2025). *Frontiers in Nutrition.* https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2025.1558381/full
- CIAF classification: is it more useful? *Bulletin of the WHO* (2006). https://www.scielosp.org/article/bwho/2006.v84n4/335-335/en/
- Child malnutrition in rural India through CIAF: NFHS-5 (2026). *BMC Public Health.* https://link.springer.com/article/10.1186/s12889-026-26186-x
- Intersectional analysis of CIAF in India (2021). *Int. J. for Equity in Health.* https://equityhealthj.biomedcentral.com/articles/10.1186/s12939-021-01499-y
- Socio-economic inequality in anthropometric failure, CNNS 2016–18 (2021). *Int. J. for Equity in Health.* https://link.springer.com/article/10.1186/s12939-021-01512-4
- Determinants of stunting/wasting/underweight, DHS 2019–21 (2026). *Health Care Science.* https://onlinelibrary.wiley.com/doi/10.1002/hcs2.70073
- Regional distribution of anthropometric failure in India (NFHS-5). *PMC.* https://pmc.ncbi.nlm.nih.gov/articles/PMC10416325/
- Double burden using extended CIAF, NFHS-5: WHO vs Indian growth standards (2025). *Indian Pediatrics.* https://link.springer.com/article/10.1007/s13312-025-00027-3
- Multidimensional correlates of stunting: spatial ML + explainable AI (2025). *Stats.* https://doi.org/10.3390/stats9020034
- RISE: feature relevance framework in malnutrition analytics (2025). *Frontiers in Public Health.* https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1663373/full
- ML approach to household stunting using NFHS-5 + satellite data (2024). *ScienceDirect.* https://www.sciencedirect.com/science/article/abs/pii/S089990072400323X
- NFHS-5 microdata. *World Bank Microdata Library.* https://microdata.worldbank.org/index.php/catalog/4482
- DHS Program data access. https://dhsprogram.com/data/
