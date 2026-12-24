# Annotated Bibliography — CIAF + Economics + ML Project

Real, citable papers grouped by the section of the literature review they support.
Each entry: full reference, link, and a one-line note on how to use it. Verify
page numbers / DOIs against the source before final submission.

---

## A. Foundations — the CIAF measure

1. **Nandy, S., Irving, M., Gordon, D., Subramanian, S.V., Davey Smith, G. (2005).**
   *Poverty, child undernutrition and morbidity: new evidence from India.*
   **Bulletin of the WHO, 83(3), 210–216.**
   https://pubmed.ncbi.nlm.nih.gov/15798845/ ·
   open PDF: https://www.bristol.ac.uk/poverty/downloads/healthinequalities/whobullciaf.pdf
   → The defining CIAF paper (introduces the A–F + Y groups for India). **Cite first** when you define the outcome.

2. **Svedberg, P. (2000).** *Poverty and Undernutrition: Theory, Measurement, and
   Policy.* Oxford University Press.
   → Origin of the anthropometric-failure idea (Svedberg is the economist who
   proposed it). Cite for the conceptual/economic origin.

3. **The CIAF: an alternative indicator of malnutrition in young children**
   (University of Bristol record).
   https://research-information.bris.ac.uk/en/publications/the-composite-index-of-anthropometric-failure-ciaf-an-alternative/
   → Use for the formal definition and rationale of the index.

4. **CIAF classification: is it more useful?** *Bulletin of the WHO* (2006).
   https://www.scielosp.org/article/bwho/2006.v84n4/335-335/en/
   → Early commentary/critique — useful for the "limitations of CIAF" paragraph.

5. **A Composite Index of Child Nutrition with Application to India (2025).**
   *Social Indicators Research.*
   https://link.springer.com/article/10.1007/s11205-025-03676-w
   → Recent methodological refinement of composite nutrition indices; cite to show the measure is still evolving.

---

## B. CIAF / anthropometric failure in India — empirical (NFHS)

6. **Understanding child malnutrition in rural India through the CIAF: evidence
   from NFHS-5 (2026).** *BMC Public Health.*
   https://link.springer.com/article/10.1186/s12889-026-26186-x
   → Closest recent precedent; benchmark your prevalence and determinants against it.

7. **Regional distribution of anthropometric failure among under-five children and
   its determinants in India (NFHS-5).** *PMC.*
   https://pmc.ncbi.nlm.nih.gov/articles/PMC10416325/
   → Reports ~52% CIAF and regional (West/East/Central) burden — cite for descriptive context.

8. **Determinants of stunting, wasting, and underweight among children under 5 in
   India: evidence from the 2019–21 DHS (2026).** *Health Care Science (Wiley).*
   https://onlinelibrary.wiley.com/doi/10.1002/hcs2.70073
   → Logistic-regression determinants and odds ratios; supports your feature choice and expected directions.

9. **Co-occurrences of forms of child undernutrition in India: insights from NFHS
   (2025).** *Nutrients, 17(6), 977.*
   https://www.mdpi.com/2072-6643/17/6/977
   → On how stunting/wasting/underweight overlap — the conceptual case for a composite outcome.

10. **An intersectional analysis of the CIAF in India (2021).** *International
    Journal for Equity in Health.*
    https://equityhealthj.biomedcentral.com/articles/10.1186/s12939-021-01499-y
    → Equity/intersectionality angle on CIAF; bridges to your inequality section.

---

## C. Extensions — extended CIAF, double burden, added dimensions

11. **Double burden of malnutrition in under-five children (NFHS-5) using extended
    CIAF: WHO 2006 vs 2019 Indian growth references (2025).** *Indian Pediatrics.*
    https://link.springer.com/article/10.1007/s13312-025-00027-3
    → The eCIAF (adds overweight groups G, H) and the growth-standard sensitivity — cite if you take the double-burden stretch goal, and to pre-empt critiques.

12. **CIAF to assess malnutrition in LMICs across Africa, Asia, Europe: a
    state-of-the-art review (2025).** *Frontiers in Nutrition.*
    https://www.frontiersin.org/journals/nutrition/articles/10.3389/fnut.2025.1558381/full
    → Best single citation to summarise CIAF's status, variants, strengths and limitations.

---

## D. Machine learning for child undernutrition

13. **Prediction of undernutrition and its predictors among under-five children in
    Bangladesh using explainable ML (2024).** *PLOS One, 19(12), e0315393.*
    https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0315393
    → Template study: Boruta feature selection + LR/ANN/RF/XGBoost + SHAP; XGBoost ~82% / AUC ~0.80. Cite as your methodological model.

14. **Unveiling predictive factors for household-level stunting in India: an ML
    approach using NFHS-5 and satellite data (2024).** *Soc. Sci. & Medicine.*
    https://www.sciencedirect.com/science/article/abs/pii/S089990072400323X
    → Indian NFHS-5 + ML precedent; shows wealth/poverty and environment as predictors.

15. **Multidimensional correlates of childhood stunting in India: spatial ML and
    explainable AI (2025).** *Stats, 9(2), 34.*
    https://doi.org/10.3390/stats9020034
    → For the optional spatial/district extension and SHAP interpretation.

16. **RISE: a unified framework for feature relevance in malnutrition analytics
    (2025).** *Frontiers in Public Health.*
    https://www.frontiersin.org/journals/public-health/articles/10.3389/fpubh.2025.1663373/full
    → On combining statistical + ML feature-importance — supports your SHAP attribution approach.

17. **Deep learning outperforms traditional ML in predicting childhood
    malnutrition: evidence from survey data (2026, preprint).** *arXiv.*
    https://arxiv.org/abs/2602.10381
    → Cite to justify your model choice and to note (and bound) what you are *not* doing (DL is out of scope).

---

## E. Socioeconomic inequality & decomposition (health economics)

18. **Socio-economic inequality in anthropometric failure among under-5s in India:
    CNNS 2016–18 (2021).** *International Journal for Equity in Health.*
    https://link.springer.com/article/10.1186/s12939-021-01512-4
    → The key paper applying concentration index + Wagstaff/Fairlie decomposition **to CIAF**; maternal factors dominate the rich–poor gap. Central to your inequality section.

19. **Socio-economic inequality in malnutrition among children in India: 640
    districts, NFHS (2015–16) (2020).** *International Journal for Equity in Health.*
    https://equityhealthj.biomedcentral.com/articles/10.1186/s12939-019-1093-0
    → Concentration index ≈ −0.165 for stunting; decomposition shares (education 33%, sanitation 24%). Cite for expected magnitudes.

20. **Poverty-induced inequality in nutrition among children born 2010–2021 in
    India (2024).** *PLOS One.*
    https://pmc.ncbi.nlm.nih.gov/articles/PMC11563417/
    → NFHS-4 vs NFHS-5 inequality trend; supports a round-over-round framing.

21. **Subramanyam, M.A. et al. (2010). Socioeconomic inequalities in childhood
    undernutrition in India: trends 1992–2005.** *PLOS One.*
    https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0011392
    → Long-run trend baseline; good for the historical-context paragraph.

22. **Trends in malnutrition among children in India: growing inequalities across
    economic groups (2011).** *Social Science & Medicine.*
    https://pubmed.ncbi.nlm.nih.gov/21798638/
    → Establishes that growth has *not* closed the wealth gap — your motivation.

---

## F. Data & method references (cite in Methods, not Lit Review)

23. **NFHS-5 microdata — World Bank Microdata Library.**
    https://microdata.worldbank.org/index.php/catalog/4482

24. **The DHS Program — data access & recode manual.**
    https://dhsprogram.com/data/

25. **IIPS — NFHS project (official) / NFHS-6 portal.**
    https://www.iipsindia.ac.in/content/nfhs-project · https://www.nfhsiips.in/

---

## How to thread these into the review
- **Define the outcome** with 1–5 (lead with Nandy 2005, Svedberg 2000).
- **Establish the Indian burden & determinants** with 6–10.
- **Acknowledge limitations / variants** with 4, 11, 12 (shows maturity).
- **Position the ML method** with 13–17 (note they target *single* indicators).
- **Build the economics/inequality case** with 18–22 (note they rarely use ML).
- **State the gap:** CIAF + economic feature set + ML interpretation + concentration
  index in one study — supported by everything above being one-sided.

> Tip: pull these into Zotero/Mendeley now and fix the exact volume/page/DOI for
> each from the publisher page before submission.
