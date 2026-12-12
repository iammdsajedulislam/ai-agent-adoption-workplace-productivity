# Phase 1: Dataset Audit, Initial EDA and Proposed Research Framework

**Project:** AI agent adoption and workplace productivity (2024–2026)
**Target journal:** *Journal of Information Systems and Technology Management* (JISTEM)
**Status:** Phase 1 deliverable, waiting for author approval before Phase 2 (literature review)
**Date:** 12 December 2026

All numbers below come from `phase1_audit_eda.py` run on the uploaded CSV. Nothing in this report is drawn from outside literature yet. Citations begin in Phase 2.

---

## 1. Proposed article title

**Recommended final title**

> **AI Agent Adoption Intensity, AI Skills and Workplace Productivity: An Explainable Machine Learning Analysis of Employees, 2024–2026**

Why this title:

* It names the three constructs the data actually measures (usage intensity, skill level, productivity change). The working title only named "adoption" and "productivity".
* "Explainable Machine Learning" signals the SHAP/XAI contribution, which fits JISTEM's information systems and technology management scope, without claiming novelty for ML itself.
* "Analysis of employees" makes clear the unit of analysis is the individual employee, not the firm, which reviewers will check.
* It avoids causal verbs ("effect of", "impact of"), which the cross-sectional data cannot support.

Alternatives, if you prefer a different emphasis:

1. *Beyond Adoption: How AI Skills and Human–AI Collaboration Shape Productivity Gains from AI Agents (2024–2026)* (stronger if the moderation hypothesis H3 is confirmed).
2. *Who Gains from AI Agents? Explainable Machine Learning Evidence on Heterogeneous Workplace Productivity Outcomes* (stronger if the subgroup analysis becomes the headline).

I suggest we fix the title provisionally now and confirm it after Phase 5, once we know which finding is strongest.

---

## 2. Dataset overview

| Item | Value |
|---|---|
| Files / sheets | 1 CSV file, 1 table |
| Observations | 523 rows (one row = one employee response) |
| Variables | 22 columns (1 ID, 1 year, 11 categorical, 9 numeric) |
| Survey years | 2024 (n = 120), 2025 (n = 185), 2026 (n = 218) |
| Coverage | 16 countries, 11 industries, 15 job roles, 4 company-size bands |
| Duplicate records | 0 full duplicates, 0 duplicate IDs, 0 duplicates when the ID is ignored |
| Rows with at least one missing value (raw) | 84 (16.1%) |
| Complete cases after cleaning | 426 (81.5%) |
| Data structure | Pooled (repeated) cross-sections. Each Record_ID appears once, so there is **no panel**: no employee is observed in more than one year. |

---

## 3. Data dictionary

Measurement level is inferred from the values present. Scale ranges are as observed; the questionnaire wording is not in the file (see Section 7).

| # | Variable | Type | Levels / range (after cleaning) | Missing (raw) | Proposed role |
|---|---|---|---|---|---|
| 1 | Record_ID | Identifier | AIW-0001 to AIW-0523 | 0 | Excluded |
| 2 | Year | Ordinal / time | 2024, 2025, 2026 | 0 | Control, period comparison |
| 3 | Country | Nominal | 16 countries (US 96, India 63, Canada 41, UK 40, Germany 38 …) | 0 | Control (or region grouping) |
| 4 | Industry | Nominal | 11 sectors (Technology 106 largest, Energy & Utilities 22 smallest) | 0 | Control, heterogeneity |
| 5 | Company_Size | Ordinal | Small (1–50), Medium (51–250), Large (251–1000), Enterprise (1000+) | 0 | Control |
| 6 | Job_Role | Nominal | 15 roles (Software Engineer 81 largest, Teacher/Trainer 11 smallest) | 0 | Heterogeneity (RQ4) |
| 7 | Age_Group | Ordinal | 18–24, 25–34, 35–44, 45–54, 55+ | 8 | Control, heterogeneity |
| 8 | **AI_Agent_Usage** | Ordinal (5) | No Usage (13), Low (91), Moderate (175), High (162), Very High (82) | 0 | **Key independent variable** (adoption intensity) |
| 9 | AI_Agent_Type | Nominal | 8 agent types + "No Agent" | 0 | Independent variable (adoption type) |
| 10 | Tasks_Automated | Count | 0–150 | 5 | Mediator / adoption depth |
| 11 | Hours_Saved_Per_Week | Continuous | 0–36.5 h | 8 | Secondary outcome / mediator |
| 12 | **Productivity_Change_Percent** | Continuous | −41.5 to 91.6 % | 6 | **Primary dependent variable** |
| 13 | **AI_Skill_Level** | Ordinal (4) | Beginner, Intermediate, Advanced, Expert | 3 | **Moderator** (digital/AI skills) |
| 14 | Training_Hours | Continuous | 0–113 h | 15 | Independent variable (AI training) |
| 15 | Monthly_AI_Cost | Continuous | 0–519.66 (currency unit not stated) | 6 | Control / adoption investment |
| 16 | Job_Satisfaction | Discrete scale | 2–10 (scale assumed 1–10) | 12 | Secondary outcome |
| 17 | Trust_in_AI | Discrete scale | 1–10 | 9 | Independent variable (acceptance) |
| 18 | Workload_Level | Ordinal (4) | Low, Moderate, High, Very High | 0 | Control |
| 19 | Human_AI_Collaboration | Ordinal (4) | Low, Moderate, High, Excellent | 0 | Independent variable / moderator |
| 20 | Error_Rate | Continuous | 2.2–28.0 (% assumed) | 18 | Secondary outcome (quality) |
| 21 | Job_Risk_Level | Ordinal (4) | Low, Moderate, High, Very High | 0 | Secondary outcome (perceived displacement risk) |
| 22 | Overall_AI_Impact | Ordinal (4) | Negative (58), Neutral (151), Positive (209), Highly Positive (105) | 0 | Secondary classification target |

**Main workplace productivity indicators in the data:** Productivity_Change_Percent (primary), Hours_Saved_Per_Week, Tasks_Automated, Error_Rate (quality side of productivity) and Overall_AI_Impact (global perceived impact).

---

## 4. Data quality audit

### 4.1 Inconsistent labels (fixed by harmonisation)

Every categorical column except Year had spelling, case or whitespace variants. Examples: "U.K.", "UK", "united kingdom" → United Kingdom; "SWE", "Software Developer" → Software Engineer; "Mid", "Novice", "Adv." → Intermediate, Beginner, Advanced; "45–54" (en dash) and "45 to 54" → 45-54; trailing spaces in "Positive ", "High " etc. Values changed per column: Country 9, Industry 10, Company_Size 14, Job_Role 7, Age_Group 13, AI_Skill_Level 8, Human_AI_Collaboration 1, plus case-only fixes in seven ordinal columns. All mappings are written out in the script so a reviewer can audit them.

Two mappings involve judgement and are worth your confirmation: "Professional Services" → "Consulting & Professional Services", and "Medium" (collaboration) → "Moderate".

### 4.2 Impossible and implausible values (set to missing, flagged)

| Variable | Values removed | Reason |
|---|---|---|
| Trust_in_AI | 11 | Outside 1–10 scale |
| Job_Satisfaction | 0 | Outside the apparent 1–10 scale (only value below 2) |
| Training_Hours | −8; 243, 254, 335 | Negative hours impossible; extreme values > Q3 + 5×IQR |
| Tasks_Automated | 234, 391 | > Q3 + 5×IQR (next highest is 150) |
| Monthly_AI_Cost | 2,710.65; 3,219.23; 6,075.96 | 5–12× the next highest value (519.66), likely entry errors |
| Error_Rate | 56.0, 63.2, 67.2 | Look like decimal shifts (bulk is 2–28) |
| Productivity_Change_Percent | 128.3 | Isolated, > Q3 + 5×IQR |

The rule (Q3 + 5×IQR, far stricter than the usual 1.5×IQR) removes only gross errors. Ordinary skew remains, and moderate outliers (e.g. productivity −41.5 or 91.6) are kept. In Phase 5 I will rerun the main tests with these 18 values restored, as a robustness check.

### 4.3 Missing values

After cleaning, missingness ranges from 0.6% (AI_Skill_Level) to 4.0% (Error_Rate); 7 rows lack the primary outcome. The pattern is small and scattered (Figure 1). Plan: drop the 7 rows with missing outcome; use median/mode imputation inside the ML cross-validation folds (to avoid leakage), and multiple imputation (MICE) as a sensitivity check for the regression models.

### 4.4 Logical consistency checks (passed)

* All 13 "No Usage" respondents also have "No Agent", zero tasks automated, zero hours saved and zero cost. No contradictions.
* Overall_AI_Impact agrees with Productivity_Change_Percent on average (mean −2.4% for Negative up to 25.0% for Highly Positive) but the ranges overlap widely, so it is a separate perception measure, not a recoding of the productivity number.

![Figure 1](figures/fig01_missing.jpg)
![Figure 9](figures/fig09_outliers_raw.jpg)

---

## 5. Initial exploratory data analysis

### 5.1 Descriptive statistics (cleaned data)

| Variable | n | Mean | SD | Median | Min | Max | Skew |
|---|---|---|---|---|---|---|---|
| Productivity_Change_Percent | 516 | 10.03 | 14.43 | 8.05 | −41.5 | 91.6 | 0.68 |
| Hours_Saved_Per_Week | 515 | 6.88 | 7.12 | 4.30 | 0 | 36.5 | 1.63 |
| Tasks_Automated | 516 | 32.09 | 29.61 | 23.0 | 0 | 150 | 1.60 |
| Training_Hours | 504 | 17.56 | 16.62 | 13.0 | 0 | 113 | 1.79 |
| Monthly_AI_Cost | 514 | 80.09 | 73.61 | 57.44 | 0 | 519.66 | 2.03 |
| Job_Satisfaction | 510 | 6.62 | 1.75 | 7 | 2 | 10 | −0.03 |
| Trust_in_AI | 513 | 5.56 | 1.59 | 6 | 1 | 10 | 0.08 |
| Error_Rate | 502 | 9.00 | 3.69 | 8.2 | 2.2 | 28.0 | 1.08 |

Shapiro–Wilk rejects normality for every numeric variable (all p < .001). This points to non-parametric tests (Spearman, Kruskal–Wallis, Mann–Whitney) for bivariate work and robust (HC3) standard errors for regression.

### 5.2 Primary outcome

![Figure 2](figures/fig02_target_distribution.jpg)

**What it shows.** Productivity change is right-skewed with a mean of 10.0% and a median of 8.1%; 23.4% of employees report a **decline**. **Why it matters.** The outcome is not uniformly positive, so the question "for whom does adoption go with gains?" is meaningful. The heavy tails argue for robust error metrics (MAE alongside RMSE) in Phase 6.

### 5.3 Adoption intensity and productivity (RQ1)

![Figure 3](figures/fig03_prod_by_usage.jpg)

**What it shows.** Mean productivity change rises steadily with usage: No Usage 0.2%, Low 1.9%, Moderate 6.0%, High 13.2%, Very High 23.0%. Kruskal–Wallis H = 124.5, p < .001, ε² = 0.24 (large). **Caveat.** This is an association. Employees who are more productive with AI may also choose to use it more (reverse causality).

### 5.4 Skills as a possible moderator (RQ3)

![Figure 4](figures/fig04_usage_skill_heatmap.jpg)

**What it shows.** Among beginners, productivity barely moves across usage levels (0.0% to 4.5%). Among experts it climbs from 18.3% to 28.0%. This is a visual hint that skills condition the payoff from usage, to be tested formally with an interaction term in Phase 5. **Caveat.** Usage and skill are correlated (ρ = 0.59), several cells are thin (n ≤ 5) and some are empty (no Beginner–Very High beyond n = 1, no Expert–Low). That will limit the precision of the interaction estimate.

### 5.5 Correlation structure

![Figure 5](figures/fig05_spearman.jpg)

Spearman correlations with productivity change: Hours saved 0.62, Tasks automated 0.55, AI skill 0.55, Human–AI collaboration 0.54, Usage 0.48, Trust 0.47, Job satisfaction 0.45, Monthly cost 0.45, Year 0.44, Training 0.32, Error rate −0.35, Workload −0.16, Job risk 0.00.

**Implications.** (a) The adoption-related predictors are inter-correlated (usage–collaboration 0.61, skill–trust 0.58, collaboration–trust 0.65), so Phase 5 must report VIFs, and SHAP values in Phase 7 must be read with care because correlated features share credit. (b) Hours saved and tasks automated are closer to *outcomes* of adoption than to causes. Including them as predictors would partly predict productivity from itself (see Section 6.3).

### 5.6 Time and group comparisons

![Figure 6](figures/fig06_year_trend.jpg)

Mean productivity change rose from 1.6% (2024) to 7.4% (2025) to 17.5% (2026), and the usage mix and mean skill level shifted upward over the same period. Because the respondents differ each year, this is a cohort comparison, not within-person growth.

![Figure 7](figures/fig07_collab_trust.jpg)
![Figure 8](figures/fig08_role.jpg)

Kruskal–Wallis effect sizes (ε²) for productivity change by factor:

| Factor | k | H | p | ε² |
|---|---|---|---|---|
| AI_Skill_Level | 4 | 156.8 | < .001 | 0.30 |
| Human_AI_Collaboration | 4 | 152.7 | < .001 | 0.29 |
| AI_Agent_Usage | 5 | 124.5 | < .001 | 0.24 |
| Year | 3 | 99.8 | < .001 | 0.19 |
| AI_Agent_Type | 9 | 45.6 | < .001 | 0.07 |
| Industry | 11 | 26.5 | .003 | 0.03 |
| Job_Role | 15 | 29.9 | .008 | 0.03 |
| Company_Size | 4 | 15.0 | .002 | 0.02 |
| Workload_Level | 4 | 14.0 | .003 | 0.02 |
| Age_Group | 5 | 4.3 | .367 | 0.00 |

The person-level AI factors (skill, collaboration, usage) dominate; structural factors (industry, role, size) matter little; age does not matter. These p-values are unadjusted and exploratory. Phase 5 will apply multiplicity correction.

---

## 6. Suitability for modelling

### 6.1 Verdict by analysis type

| Approach | Suitable? | Reason |
|---|---|---|
| Regression (Productivity_Change_Percent) | **Yes, primary** | Continuous outcome, clear monotone signal. A quick 5-fold check gave R² ≈ 0.33 using only antecedent predictors (OLS 0.326, random forest 0.333) and ≈ 0.44 when outcome-proximate variables are added. |
| Classification (Overall_AI_Impact, 4 classes or binary Positive vs not) | **Yes, secondary** | Reasonable class sizes (smallest 58). |
| Clustering / segmentation (adoption-maturity profiles) | **Yes, exploratory** | Mix of ordinal adoption, skill, trust, collaboration variables suits k-prototypes or Gower + hierarchical clustering. |
| Time-series forecasting | **No** | Only three annual cross-sections, no repeated individuals. "Predicting future productivity" can only be framed as predicting productivity from adoption patterns, not forecasting over time. |
| Causal inference | **No (associational only)** | Cross-sectional, self-reported, no exogenous variation. |

The near-equal OLS and random forest scores already suggest the relationships are mostly monotone and close to linear. So the paper should not promise large ML gains over regression. If tree ensembles add little, we report that honestly; it is itself a finding.

### 6.2 Proposed variable roles

* **Primary outcome (Y):** Productivity_Change_Percent.
* **Secondary outcomes:** Hours_Saved_Per_Week, Overall_AI_Impact, Job_Satisfaction, Error_Rate.
* **Key predictors (adoption block):** AI_Agent_Usage, AI_Agent_Type.
* **Capability and acceptance block:** AI_Skill_Level, Training_Hours, Trust_in_AI, Human_AI_Collaboration.
* **Controls:** Year, Country (or region), Industry, Company_Size, Job_Role, Age_Group, Workload_Level.

### 6.3 Leakage guard

Tasks_Automated, Hours_Saved_Per_Week, Error_Rate and Job_Satisfaction are measured at the same time as the outcome and are plausibly consequences of it. The main model ("Model A, antecedents only") will exclude them. A second model ("Model B, + mechanisms") will add them and be presented as a decomposition, not as a fair predictive benchmark. Overall_AI_Impact will never be used as a predictor of productivity.

---

## 7. Limitations, sampling issues and potential bias

1. **Provenance unknown (most serious).** The file has no documentation of who collected it, how respondents were sampled, what the questionnaire wording was or whether consent and ethics approval exist. JISTEM's guidelines require authors to submit their questionnaires and research results to the editor. *Decision (12 Dec 2026): the author states the data were collected by survey by a co-author and later published on Kaggle. The manuscript will describe them as primary survey data; collection details (population, sampling, mode, dates, questionnaire, consent) must be supplied by the co-author. The manuscript will cite the source and note only that collection details are undocumented.* Audit note kept for the record: several features are typical of synthetic or teaching datasets: very clean monotone gradients across usage levels, no full duplicates despite injected label noise, and error types (case variants, decimal shifts, en dashes) that look deliberately inserted. **If the data are synthetic, they cannot be presented as an empirical survey of employees.** *Update: the author confirmed the data come from a public repository. The paper will treat them as secondary data, cite the repository, and state in the limitations section that how the data were collected cannot be verified. If the repository page says the data are synthetic, the framing must change.*
2. **Self-report and common-method bias.** Productivity change, usage, skill and trust all come from the same respondent at the same time. Harman's single-factor test can be reported but will not resolve this.
3. **Non-probability sample.** Country shares (US 18.4%, India 12.0%, Netherlands 2.7%) and the small No-Usage group (n = 13) do not represent any population. Generalisation must be cautious and no population weights are available.
4. **No panel.** Year differences mix real change with differences in who was surveyed.
5. **Ambiguous measurement.** "Productivity change %" has no stated baseline or reference period; Monthly_AI_Cost has no currency; Error_Rate has no unit; scales for trust and satisfaction are inferred.
6. **Endogeneity / reverse causality** between usage and productivity.
7. **Sparse cells** for the usage × skill interaction and for small roles (Teacher/Trainer n = 11).

---

## 8. Proposed research framework

### 8.1 Theoretical lens (to be grounded with sources in Phase 2)

* **Task–Technology Fit**: productivity gains depend on the fit between AI agents, tasks and users (links usage, agent type, role).
* **Technology acceptance / UTAUT family**: trust and capability shape effective use.
* **Human capital and complementarity view**: skills and training amplify returns to technology (the moderation hypothesis).

Phase 2 will confirm the precise source papers for each lens before anything is cited.

### 8.2 Research questions

* **RQ1.** Is higher AI agent usage intensity associated with higher self-reported productivity change?
* **RQ2.** Which adoption-related factors (usage, agent type, skill, training, trust, collaboration) are most strongly associated with productivity change once controls are included?
* **RQ3.** Does AI skill level moderate the association between usage intensity and productivity change?
* **RQ4.** Do productivity outcomes differ across employee groups (job role, industry, company size, age)?
* **RQ5.** How accurately can productivity change and perceived AI impact be predicted from adoption patterns, and which features drive those predictions (XAI)?

### 8.3 Hypotheses

* **H1.** Usage intensity is positively associated with productivity change (Kruskal–Wallis/Jonckheere trend test; OLS with HC3 errors).
* **H2a–c.** AI skill (H2a), trust in AI (H2b) and human–AI collaboration quality (H2c) are positively associated with productivity change, controlling for usage.
* **H3.** AI skill positively moderates the usage–productivity association (Usage × Skill interaction, simple-slopes analysis).
* **H4.** Productivity change differs across job roles and industries after controlling for adoption (ANCOVA-type OLS with group effects; post-hoc Dunn tests).
* **H5.** Non-linear ensemble models predict productivity change better than a linear baseline (repeated nested CV; Nadeau–Bengio corrected t-test). This is a genuinely open question given Section 6.1.

### 8.4 Analysis pipeline (Phases 4–8)

```
Raw CSV → harmonise labels → flag impossible values → cleaned data
   ├─ EDA (extended in Phase 4)
   ├─ Statistics: Spearman, Kruskal–Wallis/Dunn, Mann–Whitney (high vs low adopters),
   │             chi-square (usage × impact), OLS (HC3) with interaction, ordinal logistic
   │             for Overall_AI_Impact, VIF, effect sizes + 95% CIs, Holm correction
   ├─ ML: Model A (antecedents) and Model B (+ mechanisms)
   │      Regression: Linear, Ridge, Lasso, RF, Gradient Boosting, XGBoost, CatBoost
   │      Classification: Logistic, RF, XGBoost, CatBoost (impact)
   │      Repeated 5×5 nested CV, imputation and encoding inside folds
   ├─ XAI: SHAP (with grouped/correlated-feature caveats), PDP/ICE for usage × skill
   └─ Segmentation: Gower distance + hierarchical clustering into adoption-maturity profiles
```

### 8.5 Intended contribution (honest framing)

The contribution should rest on the **substantive finding**, not on the use of ML: specifically, (a) evidence on whether AI skills and human–AI collaboration condition the productivity payoff from AI agents across agent types and roles, and (b) a transparent comparison showing whether non-linear models reveal anything beyond a linear specification. Whether this is publishable depends heavily on resolving limitation 1.

---

## 9. JISTEM requirements and conflicts with the master prompt

Source: JISTEM Author Guidelines (submissions page supplied by you, read 12 Dec 2026).

| Item | Master prompt | JISTEM | Plan |
|---|---|---|---|
| Abstract | 200–250 words | ~100 words, must show objectives, focus, method and results | **Follow JISTEM (~100 words).** |
| Keywords | 5–7 | 5 | **Use exactly 5.** |
| Reference style | APA 7th | APA, "based on the Publication Manual of the APA, 6th edition (2010)" | **Follow JISTEM (APA 6)**, alphabetical, with clickable URLs/DOIs. Differences from APA 7 are small (e.g. "Retrieved from", publisher location, up to 7 authors). |
| Length | 26 sections | Max **30 pages**, double-spaced, Times New Roman or Arial 12 pt, including everything | **Condense.** The 26 sections become sub-sections of JISTEM's structure. Realistically ~7,500–8,500 words plus ~6–8 tables/figures. The full literature matrix and extra figures go to an online supplementary file. |
| Structure | 26 headings | Abstract; Introduction (objectives, justification, research question); Literature review; Research method; Results; Conclusion (with recommendations and limitations); References | Map prompt sections into these blocks (draft outline in Phase 9). |
| Figures | Publication quality | 300 dpi **JPG or GIF**, numbered, titled, placed inside the text | Figures are already exported as 300-dpi JPG. |
| File | — | MS-Word | Final manuscript delivered as .docx. |
| First page | — | Title, authors, affiliation, address, phone, email, brief CV | Separate title page. |
| Second page | — | Title, abstract, article area, 5 keywords | Included. |
| Blind review | — | Follow "Ensuring a Blind Review" | Anonymised main file with no author names or self-identifying file properties. |
| Authors | — | Max 3 co-authors (checklist says 4; inconsistent on the site); max 2 papers per author per year; ORCID required | For you to check. |
| Data / questionnaire | — | Authors must submit questionnaires and research results to the editor on request | **Needs the data provenance answer below.** |
| Fees | — | No submission or APC fees; CC BY 4.0 | — |
| AI-use declaration | — | Not mentioned | Recommend a short disclosure anyway, in line with COPE practice. |

---

## 10. Files delivered

* `phase1_audit_eda.py`: complete, executable cleaning + EDA script (`python phase1_audit_eda.py <csv> <output_dir>`).
* `cleaned_phase1.csv`: harmonised data with ordinal codes and a flag count per row.
* `audit_log.json`: every change made, with counts and removed values.
* `table_descriptives.csv`, `table_frequencies.txt`, `table_kruskal_productivity.csv`, `table_spearman.csv`.
* `figures/fig01…fig09`: 300-dpi JPG figures.

## 11. Decisions needed before Phase 2

1. ~~Data provenance~~ **Answered 12 Dec 2026: public repository (secondary data).** Source: Kaggle, "AI Agent Adoption & Workplace Productivity 2024–2026", uploader handle *eishatuzzuhra*, https://www.kaggle.com/datasets/eishatuzzuhra/ai-agent-adoption-and-workplaceproductivity20242026. The page as read on 12 Dec 2026 shows no description of how the data were collected, no licence and no version date. Its tags include "data cleaning" and "feature engineering", which suggest the data were built for practice. Still needed: the provenance, licence and version text from the page's About Dataset and Provenance sections.
2. Approve the recommended title, or pick an alternative.
3. Approve following JISTEM over the prompt where they conflict (abstract ~100 words, 5 keywords, APA 6, 30-page cap).
4. Confirm the two judgement mappings in Section 4.1 and the outlier rule in Section 4.2.
