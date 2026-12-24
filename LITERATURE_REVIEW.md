# Literature Review

This review situates the project across three strands — the CIAF measure,
machine learning for child undernutrition in India, and health-economics
inequality analysis — and then states the gap the project fills.

## 1. The Composite Index of Anthropometric Failure (CIAF)

Conventional reporting treats stunting, wasting, and underweight as separate
indicators. The **CIAF**, conceived by the economist **Peter Svedberg** and
operationalised by **Nandy et al. (2005)**, instead classifies children into a
single set of mutually exclusive failure groups (no failure; wasting only;
wasting + underweight; wasting + stunting + underweight; stunting + underweight;
stunting only; and, in later versions, underweight only). The binary CIAF — *any*
failure — captures children who would be missed by any single measure.

Applied to Indian NFHS data, CIAF consistently exposes a larger burden: roughly
**55% of under-fives** show some anthropometric failure under CIAF versus ~38%
for stunting alone (NFHS-4). Recent applications include an **intersectional
analysis of CIAF in India** (Int. J. for Equity in Health, 2021), a **rural-India
CIAF study using NFHS-5** (BMC Public Health, 2026), and work linking **flood
exposure to CIAF**. The methodological takeaway: CIAF is an established,
peer-reviewed, but still under-modelled outcome — most predictive-ML work still
targets stunting alone.

## 2. Machine learning for child undernutrition (India & South Asia)

A growing body of work applies tree ensembles and explainable AI to DHS-style
data. Studies using **XGBoost + SHAP** report **ROC-AUC ≈ 0.80** for stunting and
identify **small birth size, low maternal BMI, limited maternal education, poor
household wealth, inadequate sanitation, higher birth order, and child age** as
dominant predictors. A 2024 study fused **NFHS-5 with satellite-driven data** to
predict household-level stunting, and a Bangladesh study used **explainable ML**
to rank undernutrition predictors. These works establish the modeling template
this project adopts (interpretable ensembles + SHAP) but almost universally model
**single** indicators and stop at feature importance.

## 3. Health-economics inequality: concentration indices & decomposition

A parallel, largely separate literature measures *how unequally* malnutrition is
distributed by socioeconomic status. Using the **concentration index**, studies
find a national index of about **−0.165 for stunting** in India — failure
concentrated among the poor — with the steepest gradients in Eastern and
North-Eastern India. **Decomposition** analyses attribute inequality to its
drivers: **maternal education alone explains ~33%** of wealth-based inequality in
stunting, followed by **sanitation (~24%)**, mother's height (~8%), and place of
residence (~5%). Related work documents **poverty-induced nutrition inequality**
(PLOS One, 2024) and **growing inequalities across economic groups** over time.
This strand is economically rigorous but typically uses regression/decomposition
rather than predictive ML, and rarely uses CIAF.

## 4. The gap this project fills

Three observations motivate the design:
1. **Outcome.** Predictive-ML studies overwhelmingly target stunting; CIAF — a
   more complete, economist-originated measure — is rarely the ML target.
2. **Economics as a first-class input.** Wealth is usually one feature among many;
   NFHS-6's new emphasis on **health insurance** and the role of **maternal
   employment** are seldom foregrounded as an economic feature *set*.
3. **Two methods, one study.** Interpretable prediction (SHAP) and health-economics
   inequality measurement (concentration index + decomposition) are rarely
   combined, so we can predict *who* fails **and** quantify *how unequally* failure
   is distributed and *why*.

This project unites the three: it predicts **CIAF** with interpretable ML, reports
the **economic-feature share** of predictive importance, and computes the
**concentration index** with a decomposition — an integration that is novel at the
undergraduate level and extends naturally to a round-over-round NFHS-5 → NFHS-6
comparison once NFHS-6 microdata is released.

---

## Key references (verify and format to your citation style)

- Svedberg, P. (2000). *Poverty and Undernutrition: Theory, Measurement, and Policy.* Oxford University Press. (origin of the anthropometric-failure idea)
- Nandy, S., Irving, M., Gordon, D., Subramanian, S.V., Davey Smith, G. (2005). Poverty, child undernutrition and morbidity: new evidence from India. *Bulletin of the WHO.*
- The CIAF: an alternative indicator of malnutrition in young children (University of Bristol). https://research-information.bris.ac.uk/en/publications/the-composite-index-of-anthropometric-failure-ciaf-an-alternative/
- An intersectional analysis of the CIAF in India (2021). *Int. J. for Equity in Health.* https://equityhealthj.biomedcentral.com/articles/10.1186/s12939-021-01499-y
- Understanding child malnutrition in rural India through CIAF: evidence from NFHS-5 (2026). *BMC Public Health.* https://link.springer.com/article/10.1186/s12889-026-26186-x
- Unveiling predictive factors for household-level stunting in India: an ML approach using NFHS-5 and satellite data (2024). *ScienceDirect.* https://www.sciencedirect.com/science/article/abs/pii/S089990072400323X
- Prediction of undernutrition among under-five children in Bangladesh using explainable ML (PLOS One, 2024). https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0315393
- Socio-economic inequality in malnutrition among children in India: 640 districts from NFHS (2015–16). *Int. J. for Equity in Health.* https://equityhealthj.biomedcentral.com/articles/10.1186/s12939-019-1093-0
- Poverty-induced inequality in nutrition among children born 2010–2021 in India (2024). *PLOS One.* https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0313596
- Understanding wealth-based inequalities in child health in India: a decomposition approach (2012). *PubMed.* https://pubmed.ncbi.nlm.nih.gov/22980028/
