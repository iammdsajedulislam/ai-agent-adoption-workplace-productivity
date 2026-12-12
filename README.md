# AI Agent Adoption Intensity, AI Skills and Workplace Productivity (2024–2026)
### An explainable machine learning analysis of employees

This repository holds the data audit, exploratory data analysis (EDA), statistical tests, machine learning (ML) models, explainable AI (XAI) analysis and manuscript for an empirical study prepared for the *Journal of Information Systems and Technology Management* (JISTEM).

> **Status:** manuscript in preparation. Keep this repository **private** until the paper's blind review is finished, because a public repository could reveal the authors to reviewers.

## Quick links
| What | Where |
|---|---|
| EDA report (PDF) | [`reports/EDA_Report.pdf`](reports/EDA_Report.pdf) |
| Analysis code (PDF) | [`reports/Analysis_Code.pdf`](reports/Analysis_Code.pdf) |
| Data audit and research framework | [`reports/Phase1_Dataset_Audit_and_Research_Framework.md`](reports/Phase1_Dataset_Audit_and_Research_Framework.md) |
| Literature review (16 studies, 2024–2026) | [`reports/Phase2_Literature_Review.md`](reports/Phase2_Literature_Review.md) |
| Research gaps, contribution and full EDA | [`reports/Phase3_4_Contribution_and_EDA.md`](reports/Phase3_4_Contribution_and_EDA.md) |
| Manuscript (anonymised, JISTEM format) | [`manuscript/Manuscript_JISTEM_anonymised.docx`](manuscript/Manuscript_JISTEM_anonymised.docx) · [PDF](manuscript/Manuscript_JISTEM_anonymised.pdf) |
| Supplementary material | [`manuscript/Supplementary_Material.docx`](manuscript/Supplementary_Material.docx) · [PDF](manuscript/Supplementary_Material.pdf) |
| Interactive chart | [`outputs/phase4/interactive_usage_skill.html`](outputs/phase4/interactive_usage_skill.html) (download and open in a browser) |
| QA report | [`QA_report.txt`](QA_report.txt) |

## Data
An online survey of employees, distributed through social media in 2026, with consent given through a digital declaration form. The file has 523 records and 22 variables, covering 16 countries, 11 industries, 15 job roles and 8 AI agent types. The anonymised dataset is also published on [Kaggle](https://www.kaggle.com/datasets/eishatuzzuhra/ai-agent-adoption-and-workplaceproductivity20242026). The raw file is in [`data/`](data/), and the cleaned analysis sample is in `outputs/phase4/analysis_sample.csv`.

## Key findings
- AI agent usage is positively associated with self-reported productivity change. Mean change rises from 0.2% with no usage to 23.0% with very high usage.
- **The association depends on AI skill.** For beginners, heavier usage is not associated with higher productivity (slope −1.08, 95% CI [−3.94, 1.78]). For experts it is clearly positive (slope 3.64, 95% CI [0.81, 6.48]). The usage × skill interaction is b = 1.57, p = .017, and it holds in all five robustness checks.
- **Trust in AI** and **AI skill** are the most robust correlates of productivity.
- **ML benchmark:** ridge regression had a cross-validated R² of 0.371. Random forest, gradient boosting, XGBoost and CatBoost (R² 0.33–0.35) were not significantly better than linear regression (corrected resampled t-test). Logistic regression classified perceived positive AI impact with an AUC of 0.86.
- **Segmentation:** emerging adopters (n = 287) averaged a 3.4% productivity change, compared with 18.4% for advanced adopters (n = 229).

All results are associations from cross-sectional data and do not show causal effects.

## Repository structure
```
code/            analysis pipeline (Python) + run_all.sh + requirements
data/            raw survey data
outputs/
  phase1/        cleaning log, cleaned data, descriptive tables, figures 1–9
  phase4/        EDA tables, figures 10–18, interactive HTML chart
  phase5_8/      regression, ML, XAI, segmentation results (JSON/CSV) + figures
  manuscript_figures/  research model diagram
reports/         phase reports (Markdown) + EDA_Report.pdf + Analysis_Code.pdf
manuscript/      JISTEM manuscript, title page, supplementary material (.docx + .pdf)
supplementary/   literature comparison matrix (CSV)
```

## Reproduce
```bash
pip install -r code/requirements.txt     # tested versions: code/environment_versions_used.txt
bash code/run_all.sh                     # about 10 min on 4 cores; seeds fixed at 42
```
`run_all.sh` runs the following steps in order:
1. Audit and cleaning
2. EDA
3. Statistics (hierarchical OLS with HC3 errors, interaction, ordinal logit, Holm correction, robustness checks)
4. ML and XAI (7 regressors, 6 classifiers, nested tuning, repeated 5×5 cross-validation, SHAP, partial dependence plots)
5. Segmentation
6. Manuscript build and QA

## Methods at a glance
- **Leakage control:** outcome-proximate variables (hours saved, tasks automated, error rate, job satisfaction, perceived impact) are excluded from the main predictive model. All preprocessing runs inside the cross-validation pipelines. A label-permutation test gives R² ≈ −0.05.
- **Explainability:** SHAP values are treated as predictive relevance only, not as causal effects.

## Citation and licence
A citation will be added after publication. No licence has been chosen yet: all rights are reserved until the authors pick one.
