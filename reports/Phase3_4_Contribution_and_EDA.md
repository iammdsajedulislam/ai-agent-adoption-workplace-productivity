# Phases 3 and 4: Research Gaps, Contribution and Comprehensive EDA

**Working title:** AI Agent Adoption Intensity, AI Skills and Workplace Productivity: An Explainable Machine Learning Analysis of Employees, 2024–2026
**Date:** 12 December 2026
**Analysis sample:** N = 516 employees with an observed outcome (523 records minus 7 with missing or invalid productivity change)

All numbers come from `phase4_eda.py` (Phase 4) and `phase1_audit_eda.py` (Phase 1). All p-values in this phase are exploratory. Confirmatory tests with multiplicity control follow in Phase 5.

---

# PART A: PHASE 3, RESEARCH GAPS AND ORIGINAL CONTRIBUTION

## A1. Data collection (as supplied by the author, 12 Dec 2026)

The data were collected by a co-author through an **online survey distributed via social media in 2026**. Participation was voluntary, and informed consent was obtained through **mutual discussion and a digital consent declaration form**. The anonymised dataset was later made publicly available on Kaggle (citation in Phase 2).

**Still to be supplied before the methods section is final** (marked as placeholders in the draft):

* [PLACEHOLDER: target population and eligibility criteria]
* [PLACEHOLDER: platforms used and recruitment message]
* [PLACEHOLDER: exact fieldwork dates]
* [PLACEHOLDER: number reached / response rate]
* [PLACEHOLDER: questionnaire wording and response scales]
* [PLACEHOLDER: ethics committee approval, or a statement of why it was not required]
* **Meaning of the Year variable (2024/2025/2026) given a single 2026 fieldwork.** A question card in the thread asks about this. Until it is answered, Year is treated only as a control and not as a time trend.

**Methodological implication for the paper.** A social-media survey is a **non-probability (convenience) sample** with self-selection. The manuscript will say so, and it will rest its credibility on the transparent audit (Phase 1), the internal consistency checks and the robustness analyses (Phase 5).

## A2. Research gaps (from the Phase 2 literature)

| # | Gap | Supporting literature | What this study adds |
|---|---|---|---|
| G1 | Evidence on AI and productivity comes mainly from **single-firm, single-occupation** experiments | Brynjolfsson et al. (2025); Cui et al. (2026); Dell'Acqua et al. (2026); Jia et al. (2024) | Cross-setting evidence: 16 countries, 11 industries, 15 roles, 8 agent types |
| G2 | Conflicting findings on **who gains**. Prior studies measure **domain** skill, not **AI-specific** skill. | Levelling: Brynjolfsson et al. (2025), Dell'Acqua et al. (2026), Doshi & Hauser (2024). Complementarity: Jia et al. (2024), Wang et al. (2024). AI literacy: Pinski & Benlian (2024) | Tests AI skill level as a moderator of the usage–productivity association |
| G3 | Usage, skill, trust and collaboration quality are **studied in isolation** | Vaccaro et al. (2024); Marimon et al. (2025) | Models all four jointly and ranks their predictive contribution with SHAP |
| G4 | **Agent-type heterogeneity** is largely unexamined | Bankins et al. (2024); Jia et al. (2025) | Compares eight agent types, including multi-agent systems |
| G5 | **Linear SEM and RCT designs dominate**, so non-linearities and thresholds are rarely examined | Marimon et al. (2025); Maldonado-Canca et al. (2026) | Transparent linear-vs-ensemble benchmark with XAI |

## A3. Original contribution (to be confirmed by Phase 5–7 results)

1. **Skill-conditioned returns to AI agent use.** Phase 4 already shows a pattern that speaks to G2. The usage–productivity slope is flat for AI beginners (0.9 points per usage level, 95% CI −1.2 to 2.9) and about five times steeper for intermediate and advanced users (4.3 and 4.5 points per level). This suggests a **threshold of AI competence** below which more use does not go with higher productivity. That helps reconcile the levelling vs. complementarity debate: domain-skill levelling and AI-skill complementarity can hold at the same time.
2. **A joint, comparative model of the drivers** (usage, AI skill, trust, collaboration quality, training, agent type) across many occupations and industries.
3. **Agent-type heterogeneity.** Multi-agent systems and data-processing agents are associated with the largest reported gains, but part of this reflects their users' higher usage and skill. Phase 5 will test whether the difference survives adjustment.
4. **Honest ML positioning.** No novelty is claimed for using ML. ML is used to test for non-linearity and to rank drivers, and if linear models perform as well, that is reported as a finding.

**What the paper will not claim:** causal effects, population representativeness or within-person change over time.

## A4. Final research questions and hypotheses (refined after EDA)

* **RQ1 / H1.** AI agent usage intensity is positively associated with self-reported productivity change.
* **RQ2 / H2a–c.** AI skill (H2a), trust in AI (H2b) and human–AI collaboration quality (H2c) are positively associated with productivity change, controlling for usage and covariates.
* **RQ3 / H3.** AI skill positively moderates the usage–productivity association, with a weak or no association among beginners (threshold form).
* **RQ4 / H4.** Productivity change differs across AI agent types after controlling for usage and skill. Differences across regions are expected to be negligible (exploratory, no directional hypothesis).
* **RQ5 / H5.** Ensemble ML models do not substantially outperform a well-specified linear model with interactions (stated as an open test; either result is informative).

Change from Phase 1: H4 now focuses on **agent type** (where EDA shows variation) rather than job role and industry (small effects, ε² ≈ 0.03). Region is added as an exploratory check of generalisability.

---

# PART B: PHASE 4, COMPREHENSIVE EXPLORATORY DATA ANALYSIS

Figures 1–9 are in the Phase 1 report. Figures 10–18 are new. All figures are 300 dpi JPG, which is JISTEM's format.

## B1. Dataset overview

| Item | Value |
|---|---|
| Analysis sample | 516 employees |
| Variables | 21 substantive variables + 8 ordinal codes + derived Adopter_Group and Region |
| Regions (derived from 16 countries) | North America 137, Europe 117, South Asia 84, East/SE Asia & Oceania 84, Middle East & Africa 49, Latin America 45 |
| Remaining missing values in predictors | ≤ 4.1% per variable (handled inside CV folds in Phase 6) |

## B2. Frequency distributions

![Figure 10](figures/fig10_freq_ordinal.jpg)

**What it shows.** Usage is concentrated at Moderate (34%) and High (31%); only 13 respondents (2.5%) report no usage. AI skill peaks at Intermediate (40%), and Experts are 10%. Perceived overall impact is mostly Positive (40%) or Highly Positive (20%); 11% report Negative.
**Implications.** The tiny No-Usage group (n = 13) is too small to serve as a "non-adopter" comparison group. High vs low adopter comparisons will therefore pool No Usage with Low. Sparse cells mean ordinal variables should enter the models as ordinal codes or with merged categories.
**Relevance.** This defines the comparison groups for RQ1 and RQ3.

![Figure 11](figures/fig11_freq_nominal.jpg)

**What it shows.** Technology (21%) is the largest industry and Software Engineer (16%) the largest role. Multi-agent systems (18%) and content-generation agents (16%) are the most common agent types.
**Implications.** Small roles (e.g. Teacher/Trainer n = 11) will be grouped or used only as controls. Results should not be broken down by role in the main text.

## B3. Distributions of numeric variables

![Figure 12](figures/fig12_numeric_dist.jpg)

**What it shows.** Hours saved, tasks automated, training hours, AI cost and error rate are all right-skewed (skew 1.1–2.0). Trust and job satisfaction are roughly symmetric. The outcome is moderately right-skewed (0.68) with a meaningful negative tail.
**Implications.** Non-parametric bivariate tests are used throughout. Log(1+x) transformations will be tested for the skewed predictors in the linear models (tree models are unaffected). Regression will use HC3 robust standard errors.

## B4. Target-variable analysis

**Primary outcome: Productivity_Change_Percent.** Mean 10.0%, median 8.1%, SD 14.4; 23.4% report a decline (Figure 2).

Mean productivity change with 95% CI, by usage and by AI skill:

| Usage | n | Mean | 95% CI | Share reporting decline |
|---|---|---|---|---|
| No Usage | 13 | 0.2 | −2.4 to 2.8 | 38.5% |
| Low | 90 | 1.9 | −0.1 to 4.0 | 46.7% |
| Moderate | 174 | 6.0 | 4.3 to 7.7 | 27.6% |
| High | 158 | 13.2 | 10.8 to 15.7 | 15.8% |
| Very High | 81 | 23.0 | 20.1 to 26.0 | 1.2% |

| AI skill | n | Mean | 95% CI |
|---|---|---|---|
| Beginner | 129 | 0.7 | −1.0 to 2.4 |
| Intermediate | 205 | 7.8 | 6.1 to 9.6 |
| Advanced | 126 | 16.9 | 14.4 to 19.3 |
| Expert | 53 | 25.2 | 21.8 to 28.6 |

**Interpretation.** Both gradients are monotone, and the confidence intervals of adjacent groups barely overlap from Moderate usage upwards. Spearman ρ (usage, productivity) = 0.48, p < .001. Low-usage respondents report a decline **more often** than non-users (46.7% vs 38.5%). This could indicate an early-adoption dip, but n = 13 for non-users makes it fragile.

**Secondary outcome: Overall_AI_Impact.**

![Figure 18](figures/fig18_secondary.jpg)

**What it shows.** Perceived impact tracks measured change on average (left panel), but the categories overlap heavily: some "Highly Positive" respondents report declines. Job satisfaction rises with usage (right panel).
**Implications.** Overall_AI_Impact is a distinct perception measure and a valid secondary classification target. It must never be used as a predictor of productivity (leakage).

## B5. Correlation analysis

Figure 5 (Phase 1) gives the full Spearman matrix. Key points: productivity correlates most strongly with hours saved (0.62), AI skill (0.55), tasks automated (0.55), collaboration quality (0.54), usage (0.48) and trust (0.47); it is negatively correlated with error rate (−0.35). Inter-predictor correlations reach 0.65 (collaboration–trust), so multicollinearity diagnostics (VIF) are required in Phase 5.

## B6. High vs low adopters

High adopters = High or Very High usage (n = 239); low/non adopters = No Usage or Low (n = 103). Mann–Whitney U tests, with rank-biserial r as the effect size:

| Variable | Median, high | Median, low | p | r (rank-biserial) |
|---|---|---|---|---|
| Productivity change (%) | 14.6 | 1.3 | < .001 | 0.60 (large) |
| Hours saved per week | 8.4 | 1.2 | < .001 | 0.93 (very large) |
| Trust in AI | 6.0 | 4.0 | < .001 | 0.62 (large) |
| Job satisfaction | 7.0 | 6.0 | < .001 | 0.49 (medium–large) |
| Training hours | 18.0 | 7.5 | < .001 | 0.43 (medium) |
| Error rate | 7.6 | 9.5 | .006 | −0.20 (small; lower for high adopters) |

![Figure 13](figures/fig13_high_vs_low.jpg)

**Interpretation.** High adopters differ from low adopters on almost every dimension, not only productivity. They are also more trusting, more trained and more satisfied. This **co-movement** is why simple group comparisons cannot isolate the role of usage, and why the multivariable models in Phases 5–6 are needed.

## B7. Group-wise comparisons (categorical associations)

Chi-square tests of independence:

| Pair | χ² | df | p | Cramér's V | Expected cells < 5 |
|---|---|---|---|---|---|
| Usage × Overall impact | 103.0 | 12 | < .001 | 0.26 | 15% |
| AI skill × Usage | 203.7 | 12 | < .001 | 0.36 | 15% |
| Collaboration × Overall impact | 162.7 | 9 | < .001 | 0.32 | 0% |
| AI skill × Overall impact | 177.2 | 9 | < .001 | 0.34 | 0% |

Two tables have 15% of expected counts below 5 (under the 20% rule of thumb). Phase 5 will confirm them with Monte-Carlo exact p-values.

![Figure 14](figures/fig14_usage_impact.jpg)

**What it shows.** The share of "Negative" impact falls steadily as usage rises, and "Highly Positive" rises. Very High users almost never report negative impact.

**Agent type and industry.**

![Figure 15](figures/fig15_type_industry.jpg)

**What it shows.** Multi-agent systems (mean 16.8%) and data-processing agents (13.8%) sit above the sample mean. Content-generation (6.3%), customer-service (6.7%) and scheduling agents (7.1%) sit below it. After Holm correction for 28 pairwise comparisons, multi-agent systems differ significantly from five other agent types (p_Holm from < .001 to .038).
**Caveat.** Agent type is **confounded** with usage and skill. Multi-agent users have the highest mean usage (2.75 on a 0–4 scale) and skill (1.49 on 0–3); customer-service agent users have the lowest (2.21 and 1.21). Industry shows the same pattern: Finance & Banking and Technology rank high on productivity, usage and skill alike. H4 must therefore be tested *after* adjusting for usage and skill.

**Region.** No regional difference in productivity change (Kruskal–Wallis H = 2.94, df = 5, p = .71; regional means 8.2%–11.6%). This supports the generalisability of the patterns across regions in this sample.

## B8. Feature relationships and moderation preview

![Figure 16](figures/fig16_relationships.jpg)

**What it shows.** Productivity rises with training hours and trust in AI. Both relationships flatten at high values (LOWESS). Colours show that Experts and Advanced users sit at the top of each cloud. AI spend shows a positive but noisy association.
**Implications.** The diminishing returns to training and trust justify testing non-linear terms (splines) in the linear model and are a reason to consider tree ensembles (H5).

![Figure 17](figures/fig17_interaction_profile.jpg)

Slope of productivity change per one-step increase in usage, estimated separately within each skill level (simple OLS on the ordinal code):

| AI skill | n | Slope (points per usage level) | 95% CI | p |
|---|---|---|---|---|
| Beginner | 129 | 0.88 | −1.18 to 2.93 | .404 |
| Intermediate | 205 | 4.31 | 2.47 to 6.15 | < .001 |
| Advanced | 126 | 4.46 | 1.56 to 7.36 | .003 |
| Expert | 53 | 4.64 | −0.39 to 9.67 | .077 |

**Interpretation.** For beginners, more usage is not associated with higher productivity. From intermediate skill upwards, each usage step goes with about 4.3–4.6 more percentage points. The expert slope is similar in size but imprecise (n = 53). This is the clearest evidence for **H3** in its threshold form, and Phase 5 will test it formally (Usage × Skill interaction, Johnson–Neyman intervals).
**Caveat.** The cells are unbalanced: few beginners use agents very heavily, and few experts use them lightly. The interaction is therefore estimated mostly from the middle of the distribution.

## B9. Time variable (pending clarification)

AI skill shifts strongly with Year: Beginners are 49% of 2024 records and 11% of 2026 records, and Advanced or Expert users rise from 10% to 56%. Mean productivity change also rises (1.6% → 7.4% → 17.5%). Because the fieldwork took place in 2026, interpreting Year as a time trend is **not justified until its meaning is confirmed**. For now, it enters the models only as a control.

## B10. Interactive visualisation

`interactive_usage_skill.html` is a Plotly box plot of productivity by usage and skill with every respondent shown. Hovering shows role, industry, agent type and country. It is useful for exploration and as online supplementary material. JISTEM's print figures remain the static JPGs.

---

## Summary of EDA implications for Phases 5–6

1. Use non-parametric bivariate tests and robust (HC3) regression.
2. Test H3 with an interaction model plus a threshold contrast (Beginner vs the rest).
3. Adjust agent-type and industry comparisons for usage and skill.
4. Exclude outcome-proximate variables (hours saved, tasks automated, error rate, job satisfaction) from the main predictive model (Model A).
5. Treat Year as a control until its meaning is confirmed.
6. Expect modest gains from ML over linear models, and report whatever is found.

## Files

* `phase4_eda.py`: complete executable EDA script (`python phase4_eda.py cleaned_phase1.csv <output_dir>`)
* `analysis_sample.csv`, `phase4_summary.json`
* Tables: `table_high_vs_low_adopters.csv`, `table_chisquare.csv`, `table_agent_type_pairwise.csv`, `table_usage_slope_by_skill.csv`
* Figures 10–18 (`figures/`), `interactive_usage_skill.html`
