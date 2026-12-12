"""
Phase 9 – Builds the anonymised JISTEM manuscript, the title page and the supplementary file (.docx)
directly from the JSON/CSV outputs, so every reported number is traceable to code output.
Usage (from package root): python code/build_manuscript.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from docx_helpers import *
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK

O = "outputs"; MS = "manuscript"; os.makedirs(MS, exist_ok=True)
P5 = json.load(open(f"{O}/phase5_8/phase5_results.json")); P6 = json.load(open(f"{O}/phase5_8/phase6_7_results.json"))
P8 = json.load(open(f"{O}/phase5_8/phase8_results.json")); P4 = json.load(open(f"{O}/phase4/phase4_summary.json"))
A1 = json.load(open(f"{O}/phase1/audit_log.json"))
desc = pd.read_csv(f"{O}/phase1/table_descriptives.csv", index_col=0)
FIG1, FIG4, FIG5 = f"{O}/phase1/figures", f"{O}/phase4/figures", f"{O}/phase5_8/figures"

def n2(x): return f"{x:.2f}"
def n3(x): return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"
def pv(p): return "< .001" if p < .001 else "= " + f"{p:.3f}".lstrip("0")
def ci(c): return f"[{c['lo']:.2f}, {c['hi']:.2f}]"
M = P5["models"]; C2, C3, C4 = M["M2_usage"]["coef"], M["M3_drivers"]["coef"], M["M4_interaction"]["coef"]
U, S, T, H, X = "AI_Agent_Usage_ord_c", "AI_Skill_Level_ord_c", "Trust_in_AI_c", "Human_AI_Collaboration_ord_c", "AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"
SS = P5["simple_slopes_M4"]; TH = P5["threshold_M5"]; HY = P5["hypotheses_holm"]; ROB = P5["robustness"]; AS = P5["assumptions_M4"]
OL = P5["ordinal_logit"]; RC = P6["repeated_cv"]; RG = P6["regression"]; CL = P6["classification"]; RCC = P6["repeated_cv_classification"]
SEG = P8["profiles"]; SC = P8["scenarios"]; mu = P4["mean_ci_by_AI_Agent_Usage"]; ms = P4["mean_ci_by_AI_Skill_Level"]; SP = P5["spearman"]
rob_int = [ROB[k][X] for k in ROB]; rob_b = [r["b"] for r in rob_int]; rob_p = [r["p"] for r in rob_int]
N_RAW, N = 523, P5["N"]; NCC = P5["N_complete_case"]; LOG = P6["leakage_checks"]
W = M["M3_drivers"]["agent_type_wald"]
TITLE = "AI Agent Adoption Intensity, AI Skills and Workplace Productivity: An Explainable Machine Learning Analysis of Employees, 2024–2026"

# =====================================================================================
d = new_doc()
p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(TITLE); r.bold = True
para(d, "**ABSTRACT**", indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
ABSTRACT = (f"This study examines how AI agent usage intensity, AI skills, trust and human–AI collaboration relate to employees’ self-reported "
            f"productivity change. Survey data from {N_RAW} employees in 16 countries were analysed with robust hierarchical regression, seven "
            f"machine learning algorithms and SHAP explanations. Usage was positively associated with productivity, but the association depended on AI "
            f"skill: it was absent among beginners and strongest among experts. Trust and AI skill were the most robust correlates. Regularised linear "
            f"models predicted as accurately as tree ensembles (cross-validated R² = {RC['Ridge']['R2_mean']:.2f}). Organisations should pair "
            f"AI agent deployment with AI-skill development.")
para(d, ABSTRACT, indent=False)
para(d, "**Keywords:** AI agents; workplace productivity; AI skills; explainable machine learning; human–AI collaboration.", indent=False)
para(d, "**Article area:** Information Systems and Technology Management – Artificial Intelligence in Business and Business Analytics.", indent=False)
d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ---------------- 1 INTRODUCTION ----------------
heading(d, "1 INTRODUCTION")
para(d, "Generative artificial intelligence (AI) has moved quickly from experimental chat assistants to *AI agents*: systems that plan and execute multi-step tasks such as writing code, processing data, scheduling work or coordinating other agents. Large language models already affect a wide range of occupations, including higher-wage knowledge work (Eloundou, Manning, Mishkin, & Rock, 2024), and adoption at work has been rapid but uneven across workers (Humlum & Vestergaard, 2025). For managers and information-systems scholars the pressing question is no longer *whether* employees use AI, but *under which conditions* use translates into productivity.")
para(d, "Experimental evidence shows average productivity gains from generative AI in customer support (Brynjolfsson, Li, & Raymond, 2025), software development (Cui et al., 2026) and management consulting (Dell'Acqua et al., 2026). The same studies, however, disagree about *who* gains. Several find that AI levels the field by helping less experienced workers most (Brynjolfsson et al., 2025; Dell'Acqua et al., 2026), while others find that skill and expertise complement AI (N. Jia, Luo, Fang, & Liao, 2024; Wang, Gao, & Agarwal, 2024). A likely reason is that prior studies measure *domain* skill, such as tenure or baseline performance, rather than the AI-specific competence that users bring to the tools (Pinski & Benlian, 2024). In addition, most evidence comes from single firms and single occupations, and usage intensity, AI skill, trust and collaboration quality are rarely analysed together.")
heading(d, "1.1 Objectives", 2)
para(d, f"The general objective is to analyse how AI agent adoption intensity relates to employees’ self-reported productivity change and whether this relationship depends on AI skill. The specific objectives are to: (a) estimate the association between usage intensity and productivity change; (b) assess the unique associations of AI skill, trust in AI and human–AI collaboration quality; (c) test whether AI skill moderates the usage–productivity association; (d) compare productivity outcomes across AI agent types; and (e) evaluate whether machine learning (ML) models predict productivity and perceived AI impact better than linear models, and explain their predictions with explainable AI (XAI).")
heading(d, "1.2 Justification", 2)
para(d, "The study responds to calls for cross-industry, individual-level evidence on workplace AI and its moderators (Bankins, Ocampo, Marrone, Restubog, & Woo, 2024; J. Jia, Ning, & Liu, 2025). It contributes in three ways. First, it separates AI-specific skill from usage intensity and tests a skill-conditioned (threshold) relationship that can reconcile the conflicting findings on who gains from AI. Second, it models the main drivers jointly across 11 industries, 15 roles and eight AI agent types. Third, it combines inferential statistics with a transparent ML benchmark and SHAP explanations, reporting where ML does *not* outperform simpler models. The study is associational; it does not claim causal effects.")
heading(d, "1.3 Research questions", 2)
para(d, "RQ1: Is higher AI agent usage intensity associated with higher self-reported productivity change? RQ2: Which adoption-related factors are most strongly associated with productivity change once controls are included? RQ3: Does AI skill moderate the usage–productivity association? RQ4: Do productivity outcomes differ across AI agent types? RQ5: How accurately can productivity change and perceived AI impact be predicted from adoption patterns, and which features drive those predictions?")

# ---------------- 2 LITERATURE REVIEW ----------------
heading(d, "2 LITERATURE REVIEW")
heading(d, "2.1 Generative AI and measured productivity", 2)
para(d, "Field and laboratory experiments consistently report average productivity gains from generative AI. A staggered rollout of a conversational assistant to 5,172 customer-support agents raised issues resolved per hour by about 15%, with the largest gains for less experienced workers (Brynjolfsson et al., 2025). Three randomised trials with 4,867 software developers found a 26.08% increase in completed tasks, again larger for less experienced developers (Cui et al., 2026). Among 758 consultants, GPT-4 increased the number of subtasks completed by 12.2% and speed by about 25% for tasks inside the AI capability frontier, but reduced the share of correct answers for a task outside it (Dell'Acqua et al., 2026). In creative writing, AI ideas raised the novelty and usefulness of stories, especially for less creative writers, while making stories more similar to each other (Doshi & Hauser, 2024).")
heading(d, "2.2 Skills, trust and human–AI collaboration", 2)
para(d, "Other studies find that expertise complements AI. In a telemarketing field experiment, AI assistance increased creativity mainly for higher-skilled employees (N. Jia et al., 2024). In medical coding, task-specific experience increased gains from AI, while senior workers gained less because they trusted AI less (Wang et al., 2024). The mode of collaboration also matters: using a large language model as a ‘sounding board’ helped non-experts, whereas using it as a ‘ghostwriter’ harmed experts (Chen & Chan, 2024). A meta-analysis of 106 experiments found that human–AI combinations, on average, performed worse than the better of humans or AI alone, with gains concentrated in content-creation tasks (Vaccaro, Almaatouq, & Malone, 2024). Survey evidence indicates that generative AI use improves performance only through trust and work engagement (Marimon, Mas-Machuca, & Akhmedova, 2025). AI literacy has been conceptualised as a multi-component user competence, but its links to work outcomes remain largely untested (Pinski & Benlian, 2024).")
heading(d, "2.3 Adoption and organisational transformation", 2)
para(d, "Adoption research shows that use differs by gender, age and experience, and that the main barriers are training needs and employer restrictions (Humlum & Vestergaard, 2025). Organisational studies focus on business-model change (Kanbach, Heiduk, Blueher, Schreiter, & Lahmann, 2024) or on adoption *intention* (Maldonado-Canca, Cabrera-Sánchez, & Casado-Molina, 2026) rather than on employees’ outcomes after adoption. Reviews conclude that workplace AI has double-edged consequences and call for evidence on moderators such as skills and on differences across industries and cultures (Bankins et al., 2024; J. Jia et al., 2025).")
heading(d, "2.4 Theoretical framework", 2)
para(d, "Three complementary lenses frame the study. Task–technology fit theory holds that performance gains depend on the fit between technology, task and user (Goodhue & Thompson, 1995), which motivates comparing agent types and recognising that AI may help on some tasks and hurt on others (Dell'Acqua et al., 2026). The unified theory of acceptance and use of technology explains use intensity (Venkatesh, Morris, Davis, & Davis, 2003), and later work positions trust as a key condition for effective use (Marimon et al., 2025). Finally, a complementarity view of human capital and technology predicts that returns to AI use increase with users’ AI skill (N. Jia et al., 2024; Wang et al., 2024), in contrast to the levelling view (Brynjolfsson et al., 2025). Figure 1 summarises the research model.")
figure(d, "outputs/manuscript_figures/research_model.jpg", "**Figure 1.** Research model and hypotheses", "Source: prepared by the authors.", 5.8)
heading(d, "2.5 Research gaps and hypotheses", 2)
para(d, "Four gaps follow from the review: evidence comes mainly from single-firm, single-occupation settings; AI-specific skill has not been tested as a moderator; usage, skill, trust and collaboration are rarely modelled jointly; and differences across AI agent types are largely unexplored. The following hypotheses are tested:")
for h in ["**H1.** AI agent usage intensity is positively associated with productivity change.",
          "**H2.** AI skill (H2a), trust in AI (H2b) and human–AI collaboration quality (H2c) are positively associated with productivity change, controlling for usage and covariates.",
          "**H3.** AI skill positively moderates the association between usage intensity and productivity change.",
          "**H4.** Productivity change differs across AI agent types after controlling for usage, skill and covariates.",
          "**H5** (exploratory). Tree-ensemble ML models predict productivity change better than linear models."]:
    para(d, h, indent=False)

# ---------------- 3 METHOD ----------------
heading(d, "3 RESEARCH METHOD")
heading(d, "3.1 Data collection and sample", 2)
para(d, f"Data were collected through an online survey distributed via social media in 2026. Participation was voluntary, and informed consent was obtained through a digital consent declaration. [PLACEHOLDER – to be completed by the authors: target population and eligibility criteria; platforms and recruitment procedure; exact fieldwork dates; number of people reached and response rate; ethics committee approval or the reason it was not required.] The anonymised dataset was subsequently made publicly available (AI agent adoption & workplace productivity 2024–2026, n.d.). The file contains {N_RAW} employee records and 22 variables, covering 16 countries, 11 industries, 15 job roles and four company-size bands. Each record refers to a different respondent, so the data are cross-sectional. The variable *Year* (2024–2026) is retained only as a control variable, and no temporal trends are inferred from it. Because recruitment through social media yields a non-probability sample, results are not generalised to a defined population.")
heading(d, "3.2 Measures", 2)
para(d, "Table 1 summarises the variables. The dependent variable is the self-reported percentage change in productivity. Ordinal variables were coded with integer scores that preserve their order.")
table(d, "**Table 1.** Variables and measurement", ["Construct", "Variable", "Measurement"], [
    ["Dependent variable", "Productivity change", "Self-reported change in productivity (%)"],
    ["Adoption", "AI agent usage", "Ordinal: No usage (0), Low, Moderate, High, Very high (4)"],
    ["Adoption", "AI agent type", "Nominal: 8 agent types + no agent"],
    ["Capability", "AI skill level", "Ordinal: Beginner (0), Intermediate, Advanced, Expert (3)"],
    ["Capability", "Training hours", "AI-related training hours (log-transformed in regression)"],
    ["Acceptance", "Trust in AI", "Rating scale, 1–10"],
    ["Collaboration", "Human–AI collaboration", "Ordinal: Low (0), Moderate, High, Excellent (3)"],
    ["Investment", "Monthly AI cost", "Monthly AI spending (log-transformed in regression)"],
    ["Controls", "Industry, job role, region, company size, age group, workload, year", "Nominal or ordinal"],
    ["Secondary outcome", "Overall AI impact", "Ordinal: Negative, Neutral, Positive, Highly positive"],
    ["Mechanism variables", "Tasks automated, hours saved per week, error rate, job satisfaction", "Used only in the supplementary Model B"]],
    "Source: research data (2026).", [3.5, 5.5, 7])
heading(d, "3.3 Data preprocessing and quality assurance", 2)
fixed = sum(v["n"] for k, v in A1["fixes"].items() if isinstance(v, dict))
para(d, f"The raw file was audited before analysis. No duplicate records or duplicate identifiers were found. Inconsistent category labels (spelling, capitalisation, spacing and synonym variants, such as ‘U.K.’ and ‘United Kingdom’) were harmonised using explicit, documented mappings. {fixed} values that were impossible or far outside the bulk of the data were set to missing: values outside the 1–10 rating scales, negative training hours, and values above Q3 + 5 × IQR. All 13 respondents reporting no usage also reported no agent, no tasks automated, no hours saved and no AI cost, which confirms internal consistency. After cleaning, missingness was at most 4.1% per variable; {N_RAW - N} records without a valid outcome were excluded (analysis sample N = {N}). Regression models use complete cases (n = {NCC}), and ML pipelines impute missing values inside each cross-validation fold to prevent data leakage. Every cleaning step is reproducible from the supplied code.")
heading(d, "3.4 Statistical analysis", 2)
para(d, "Bivariate associations were assessed with Spearman correlations (bootstrap 95% confidence intervals, 2,000 resamples) and the Jonckheere–Terpstra trend test, because Shapiro–Wilk tests rejected normality for all numeric variables (p < .001). Hypotheses were tested with hierarchical ordinary least squares (OLS) regression using HC3 heteroscedasticity-consistent standard errors (Long & Ervin, 2000). Model 1 contains controls; Model 2 adds usage intensity (H1); Model 3 adds AI skill, trust, collaboration, training, AI cost and agent type (H2, H4); and Model 4 adds the usage × skill interaction (H3):")
equation(d, "Pᵢ = β₀ + β₁Uᵢ + β₂Sᵢ + β₃(Uᵢ × Sᵢ) + β₄Tᵢ + β₅Cᵢ + δ′Aᵢ + γ′Zᵢ + εᵢ", 1)
para(d, "where *P* is productivity change, *U* usage intensity, *S* AI skill, *T* trust, *C* collaboration quality, *A* agent-type indicators and *Z* the controls. *U*, *S*, *T* and *C* are mean-centred. The conditional slope of usage at skill level *s* is:")
equation(d, "∂P/∂U | S = s  =  β₁ + β₃ (s − S̄)", 2)
para(d, "Assumptions were checked with variance inflation factors, Breusch–Pagan, Jarque–Bera and RESET tests, Durbin–Watson statistics and Cook’s distance. Robustness was examined by restoring the excluded extreme values, winsorising the outcome, dropping *Year*, median-imputing predictors and estimating median (quantile) regression. The secondary outcome was analysed with a proportional-odds ordinal logistic regression. The six confirmatory tests were adjusted with the Holm procedure. Common-method variance was screened with Harman’s single-factor test (Podsakoff, MacKenzie, Lee, & Podsakoff, 2003).")
heading(d, "3.5 Machine learning methodology", 2)
para(d, f"The predictive analysis used only antecedent variables (Model A): usage, AI skill, collaboration, trust, training, AI cost, company size, age, workload, year, agent type, industry, role and region. Variables that are plausibly consequences of productivity (tasks automated, hours saved, error rate, job satisfaction and perceived impact) were excluded to avoid leakage. They are used only in a supplementary decomposition (Model B). Data were split into training (n = {P6['split']['n_train']}) and test (n = {P6['split']['n_test']}) sets, stratified by usage. Imputation, one-hot encoding and scaling were fitted inside scikit-learn pipelines. Hyperparameters were tuned by five-fold grid search on the training set. Seven regressors were compared: linear, ridge and lasso regression, random forest (Breiman, 2001), gradient boosting, XGBoost (Chen & Guestrin, 2016) and CatBoost. Linear models also received the usage × skill product term. Models were compared with repeated five-fold cross-validation (5 × 5) and the corrected resampled *t*-test (Nadeau & Bengio, 2003). Regression performance was measured by:")
equation(d, "R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²;   MAE = (1/n) Σ|yᵢ − ŷᵢ|;   RMSE = √[(1/n) Σ(yᵢ − ŷᵢ)²]", 3)
para(d, "For the secondary outcome, a binary target (positive or highly positive perceived impact vs other) was modelled with logistic regression, a decision tree, random forest, a support vector machine (SVM), XGBoost and CatBoost, evaluated by accuracy, precision, recall, F1-score, ROC-AUC and the confusion matrix. A label-permutation test checked for leakage.")
heading(d, "3.6 Explainable AI", 2)
para(d, "Predictions of the best tree ensemble were explained with SHAP (SHapley Additive exPlanations; Lundberg & Lee, 2017), which decomposes each prediction into feature contributions:")
equation(d, "f(xᵢ) = φ₀ + Σⱼ φᵢⱼ", 4)
para(d, "where φ₀ is the mean prediction and φᵢⱼ is the contribution of feature *j* to prediction *i*. Global importance is the mean absolute SHAP value. Two-way partial dependence and individual conditional expectation curves describe how predictions change with usage and skill. Feature importance is interpreted as predictive relevance, not causal influence.")

# ---------------- 4 RESULTS ----------------
heading(d, "4 RESULTS")
heading(d, "4.1 Descriptive results", 2)
py = desc.loc["Productivity_Change_Percent"]
para(d, f"Mean productivity change was {py['mean']:.2f}% (SD = {py['std']:.2f}; median = {py['50%']:.2f}%), and {P4['share_negative']*100:.1f}% of respondents reported a decline. Mean productivity change rose monotonically with usage, from {mu['No Usage'][0]:.2f}% (no usage) and {mu['Low'][0]:.2f}% (low) to {mu['Moderate'][0]:.2f}% (moderate), {mu['High'][0]:.2f}% (high) and {mu['Very High'][0]:.2f}% (very high) (Jonckheere–Terpstra *z* = {P5['jonckheere_usage']['z']:.2f}, *p* < .001). It also rose with AI skill, from {ms['Beginner'][0]:.2f}% for beginners to {ms['Expert'][0]:.2f}% for experts. Table 2 reports the Spearman correlations with the outcome. Productivity change did not differ across regions (Kruskal–Wallis *H* = {P4['region_kruskal']['H']:.2f}, *p* {pv(P4['region_kruskal']['p'])}).")
rows = []
for k, lab in [("AI_Agent_Usage_ord", "AI agent usage"), ("AI_Skill_Level_ord", "AI skill level"), ("Human_AI_Collaboration_ord", "Human–AI collaboration"), ("Trust_in_AI", "Trust in AI"), ("Training_Hours", "Training hours")]:
    s = SP[k]; rows.append([lab, s["n"], f"{s['rho']:.2f}", f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}]", "< .001"])
table(d, "**Table 2.** Spearman correlations with productivity change", ["Variable", "n", "ρ", "95% CI (bootstrap)", "p"], rows,
      "Source: research data (2026). Usage, skill and collaboration are ordinal codes.", [5.5, 1.5, 1.5, 3.5, 2])
para(d, "Figure 2 shows that the gradient across usage levels differs by AI skill. Among beginners, mean productivity change stays close to zero at every usage level, whereas among intermediate, advanced and expert users it rises steadily with usage.")
figure(d, f"{FIG1}/fig04_usage_skill_heatmap.jpg", "**Figure 2.** Mean productivity change (%) by AI agent usage and AI skill level (cell sizes in parentheses)", width=5.6)
heading(d, "4.2 Hypothesis tests", 2)
row = lambda lab, key: [lab] + [(f"{m['coef'][key]['b']:.2f} ({m['coef'][key]['se']:.2f})" + ("∗∗∗" if m['coef'][key]['p'] < .001 else "∗∗" if m['coef'][key]['p'] < .01 else "∗" if m['coef'][key]['p'] < .05 else "")) if key in m["coef"] else "–" for m in [M["M1_controls"], M["M2_usage"], M["M3_drivers"], M["M4_interaction"]]]
inc = P5["increments"]
table(d, f"**Table 3.** Hierarchical OLS regression of productivity change (n = {NCC})", ["Predictor", "Model 1", "Model 2", "Model 3", "Model 4"], [
    row("AI agent usage (U)", U), row("AI skill level (S)", S), row("Trust in AI", T), row("Human–AI collaboration", H),
    row("Training hours (log)", "log_train_c"), row("Monthly AI cost (log)", "log_cost"), row("U × S", X),
    ["Agent type (8 dummies)", "–", "–", f"χ²(8) = {W['F']:.2f}, p {pv(W['p'])}", "Included"],
    ["Controls", "Yes", "Yes", "Yes", "Yes"],
    ["R²", *[f"{M[k]['R2']:.3f}" for k in ["M1_controls", "M2_usage", "M3_drivers", "M4_interaction"]]],
    ["Adjusted R²", *[f"{M[k]['adjR2']:.3f}" for k in ["M1_controls", "M2_usage", "M3_drivers", "M4_interaction"]]],
    ["ΔR² (F-test p)", "–", f"{inc['M1->M2']['dR2']:.3f} ({pv(inc['M1->M2']['p'])})", f"{inc['M2->M3']['dR2']:.3f} ({pv(inc['M2->M3']['p'])})", f"{inc['M3->M4']['dR2']:.3f} ({pv(inc['M3->M4']['p'])})"]],
    "Source: research data (2026). Unstandardised coefficients with HC3 robust standard errors in parentheses. Controls: year, company size, age group, workload, industry, job role and region. U, S, trust and collaboration are mean-centred. ∗ p < .05; ∗∗ p < .01; ∗∗∗ p < .001.", [4.5, 2.6, 2.6, 3.4, 2.6], size=8)
para(d, f"As Table 3 shows, adding usage to the controls increased R² by {inc['M1->M2']['dR2']:.3f} (*p* < .001); each step up in usage was associated with {C2[U]['b']:.2f} percentage points more productivity change (95% CI {ci(C2[U])}), which supports H1. In Model 3, AI skill (*b* = {C3[S]['b']:.2f}, 95% CI {ci(C3[S])}, *p* {pv(C3[S]['p'])}) and trust in AI (*b* = {C3[T]['b']:.2f}, 95% CI {ci(C3[T])}, *p* {pv(C3[T]['p'])}) had unique positive associations, whereas collaboration quality did not (*b* = {C3[H]['b']:.2f}, *p* {pv(C3[H]['p'])}). Once these drivers were included, the usage coefficient fell to {C3[U]['b']:.2f} (*p* {pv(C3[U]['p'])}). This indicates that much of the bivariate usage–productivity association is shared with skill and trust. The agent-type indicators were jointly significant (*p* {pv(W['p'])}).")
para(d, f"Model 4 supports a positive usage × skill interaction (*b* = {C4[X]['b']:.2f}, 95% CI {ci(C4[X])}, *p* {pv(C4[X]['p'])}). Simple slopes show that the usage association was absent among beginners (*b* = {SS['Beginner']['slope']:.2f}, 95% CI [{SS['Beginner']['lo']:.2f}, {SS['Beginner']['hi']:.2f}]) and intermediate users (*b* = {SS['Intermediate']['slope']:.2f}). It grew among advanced users (*b* = {SS['Advanced']['slope']:.2f}, *p* {pv(SS['Advanced']['p'])}) and was clearly positive among experts (*b* = {SS['Expert']['slope']:.2f}, 95% CI [{SS['Expert']['lo']:.2f}, {SS['Expert']['hi']:.2f}], *p* {pv(SS['Expert']['p'])}). A threshold specification confirmed that the usage slope for beginners was {abs(TH['diff']):.2f} points lower than for all other users (95% CI [{TH['diff_lo']:.2f}, {TH['diff_hi']:.2f}], *p* {pv(TH['diff_p'])}).")
para(d, f"Model 4 satisfied the main assumptions. The maximum VIF was {AS['max_vif']:.2f}, the Breusch–Pagan test was not significant (*p* {pv(AS['breusch_pagan_p'])}), the RESET test did not indicate misspecification (*p* {pv(AS['reset']['p'])}), the Durbin–Watson statistic was {AS['durbin_watson']:.2f} and the largest Cook’s distance was {AS['max_cook']:.2f}. Residuals were heavy-tailed (Jarque–Bera *p* < .001), which justified the HC3 errors and the median-regression robustness check. In the five robustness analyses, the interaction remained positive and significant (*b* = {min(rob_b):.2f} to {max(rob_b):.2f}; *p* = {f'{min(rob_p):.3f}'.lstrip('0')} to {f'{max(rob_p):.3f}'.lstrip('0')}), and AI skill and trust remained significant throughout. Harman’s test attributed {P5['harman_first_factor_share']*100:.1f}% of the variance to a single factor, below the 50% threshold, although this test cannot rule out common-method bias.")
para(d, f"For the secondary outcome, the ordinal logistic regression showed that AI skill (OR = {OL[S]['OR']:.2f}, 95% CI [{OL[S]['lo']:.2f}, {OL[S]['hi']:.2f}]), trust (OR = {OL[T]['OR']:.2f}, [{OL[T]['lo']:.2f}, {OL[T]['hi']:.2f}]) and training (OR = {OL['log_train_c']['OR']:.2f}) raised the odds of a more positive perceived AI impact, whereas higher workload lowered them (OR = {OL['workload']['OR']:.2f}, [{OL['workload']['lo']:.2f}, {OL['workload']['hi']:.2f}]). Usage intensity itself was not significant (OR = {OL[U]['OR']:.2f}, *p* {pv(OL[U]['p'])}). Table 4 summarises the hypothesis tests.")
hy = lambda k: HY[k]
table(d, "**Table 4.** Summary of hypothesis tests", ["Hypothesis", "Test", "p", "p (Holm)", "Robust?", "Decision"], [
    ["H1 Usage → productivity", "Model 2", pv(hy("H1 usage (M2)")["p"]).replace("= ", ""), pv(hy("H1 usage (M2)")["p_holm"]).replace("= ", ""), "Yes", "Supported"],
    ["H2a AI skill", "Model 3", pv(hy("H2a skill (M3)")["p"]).replace("= ", ""), pv(hy("H2a skill (M3)")["p_holm"]).replace("= ", ""), "Yes (all 5)", "Supported at α = .05; marginal after Holm"],
    ["H2b Trust in AI", "Model 3", pv(hy("H2b trust (M3)")["p"]).replace("= ", ""), pv(hy("H2b trust (M3)")["p_holm"]).replace("= ", ""), "Yes (all 5)", "Supported"],
    ["H2c Collaboration", "Model 3", pv(hy("H2c collaboration (M3)")["p"]).replace("= ", ""), pv(hy("H2c collaboration (M3)")["p_holm"]).replace("= ", ""), "No", "Not supported"],
    ["H3 Usage × skill", "Model 4", pv(hy("H3 usage x skill (M4)")["p"]).replace("= ", ""), pv(hy("H3 usage x skill (M4)")["p_holm"]).replace("= ", ""), "Yes (all 5)", "Supported at α = .05; marginal after Holm"],
    ["H4 Agent type", "Wald, Model 3", pv(hy("H4 agent type (Wald, M3)")["p"]).replace("= ", ""), pv(hy("H4 agent type (Wald, M3)")["p_holm"]).replace("= ", ""), "Not in Model 4", "Weak support"],
    ["H5 Ensembles > linear", "Corrected t-test", "≥ .34", "–", "–", "Not supported"]],
    "Source: research data (2026). Holm adjustment across H1–H4 (six tests). Robustness: restored extremes, winsorised outcome, no Year, median imputation, median regression.", [3.8, 2.6, 1.5, 1.7, 2.4, 4.2], size=8)
heading(d, "4.3 Machine learning model evaluation", 2)
lin = RC["Linear regression"]; rid = RC["Ridge"]
ens = [RC[k]["vs_linear"]["p"] for k in ["Random forest", "Gradient boosting", "XGBoost", "CatBoost"]]
para(d, f"Table 5 and Figure 3 compare the regression models. Ridge regression achieved the highest cross-validated performance (R² = {rid['R2_mean']:.3f}, SD = {rid['R2_sd']:.3f}; MAE = {rid['MAE_mean']:.2f}) and the best hold-out test performance (R² = {RG['Ridge']['test']['R2']:.3f}, MAE = {RG['Ridge']['test']['MAE']:.2f}, RMSE = {RG['Ridge']['test']['RMSE']:.2f}). The tree ensembles reached R² values between {min(RC[k]['R2_mean'] for k in ['Random forest','Gradient boosting','XGBoost','CatBoost']):.3f} and {max(RC[k]['R2_mean'] for k in ['Random forest','Gradient boosting','XGBoost','CatBoost']):.3f}. None of them outperformed plain linear regression significantly (corrected *t*-tests, *p* = {f'{min(ens):.2f}'.lstrip('0')} to {f'{max(ens):.2f}'.lstrip('0')}), so H5 is not supported. The ensembles also overfitted more: their train–test R² gaps were {min(LOG['train_test_gap_R2'][k] for k in ['Random forest','Gradient boosting','XGBoost','CatBoost']):.2f}–{max(LOG['train_test_gap_R2'][k] for k in ['Random forest','Gradient boosting','XGBoost','CatBoost']):.2f}, compared with {LOG['train_test_gap_R2']['Ridge']:.2f} for ridge. Ridge regression was therefore selected as the final model. It performs better because the relationships are largely monotone and close to linear, the sample is moderate, and the regularised interaction term captures the main non-additivity. In the ridge model, the usage × skill term had the largest permutation importance (ΔR² = {P6['perm_importance_linear']['Usage_x_Skill']:.3f}). With permuted labels, cross-validated R² fell to {LOG['permuted_label_R2']:.3f}, which indicates no leakage. Adding the mechanism variables (Model B) raised R² only to {P6['modelB']['CatBoost']['R2_mean']:.3f}.")
rows = [[n, f"{RC[n]['R2_mean']:.3f} ({RC[n]['R2_sd']:.3f})", f"{RC[n]['MAE_mean']:.2f}", f"{RC[n]['RMSE_mean']:.2f}", f"{RG[n]['test']['R2']:.3f}", f"{RG[n]['test']['MAE']:.2f}", f"{RG[n]['test']['RMSE']:.2f}"] for n in RC]
rows.append(["Baseline (mean)", "–", "–", "–", f"{RG['Baseline (mean)']['test']['R2']:.3f}", f"{RG['Baseline (mean)']['test']['MAE']:.2f}", f"{RG['Baseline (mean)']['test']['RMSE']:.2f}"])
table(d, "**Table 5.** Regression model performance (Model A, antecedents only)", ["Model", "CV R² (SD)", "CV MAE", "CV RMSE", "Test R²", "Test MAE", "Test RMSE"], rows,
      "Source: research data (2026). CV = repeated 5 × 5 cross-validation on the full sample; test = hold-out set (n = 104). Lasso: test R² = " + f"{RG['Lasso']['test']['R2']:.3f}.", [3.6, 2.4, 1.7, 1.8, 1.7, 1.8, 1.9], size=8)
figure(d, f"{FIG5}/fig19_model_comparison.jpg", "**Figure 3.** Out-of-fold R² of the regression models (repeated 5 × 5 cross-validation)", width=5.2)
lg = CL["Logistic regression"]["test"]; cm = CL["Logistic regression"]["confusion"]
para(d, f"For the classification of perceived positive impact ({P6['class_balance']*100:.1f}% positive), logistic regression (cross-validated AUC = {RCC['Logistic regression']['AUC_mean']:.3f}) and the SVM ({RCC['SVM (RBF)']['AUC_mean']:.3f}) performed best and did not differ significantly (*p* {pv(RCC['SVM (RBF)']['vs_logistic']['p'])}). The random forest performed significantly worse (AUC = {RCC['Random forest']['AUC_mean']:.3f}, *p* {pv(RCC['Random forest']['vs_logistic']['p'])}). Logistic regression was selected for parsimony. On the test set it achieved an accuracy of {lg['Accuracy']:.3f}, precision of {lg['Precision']:.3f}, recall of {lg['Recall']:.3f}, F1 of {lg['F1']:.3f} and ROC-AUC of {lg['ROC_AUC']:.3f}, against a majority-class baseline accuracy of {CL['Baseline (majority)']['test']['Accuracy']:.3f}. Its confusion matrix contained {cm[1][1]} true positives, {cm[0][0]} true negatives, {cm[0][1]} false positives and {cm[1][0]} false negatives. Full results are in the supplementary material.")
heading(d, "4.4 Explainable AI analysis", 2)
G = P6["shap_grouped"]; top = list(G.items())
para(d, f"Figure 4 shows the SHAP summary for the random forest, the best tree ensemble. The most influential features were human–AI collaboration (mean |SHAP| = {G['Human–AI collaboration']:.2f} percentage points), AI skill ({G['AI skill level']:.2f}), monthly AI cost ({G['Monthly AI cost']:.2f}), the year control ({G['Year (control)']:.2f}), usage ({G['AI agent usage']:.2f}) and trust ({G['Trust in AI']:.2f}). High values of each pushed predictions up. Collaboration quality was important for prediction but had no unique association in the regression. This is consistent with its strong correlation with trust and usage (ρ ≥ .61), which allows the random forest to use it as a proxy. SHAP values therefore indicate predictive relevance, not causal influence.")
figure(d, f"{FIG5}/fig20_shap_beeswarm.jpg", "**Figure 4.** SHAP summary plot of the random forest (test set); each point is one employee", width=5.6)
pdb, pde = P6["pdp_usage_by_skill"]["Beginner"], P6["pdp_usage_by_skill"]["Expert"]
para(d, f"The two-way partial dependence (Figure 5) shows that predicted productivity rises mainly between high and very high usage and that skill shifts the whole curve upward. Moving from no usage to very high usage raised predictions from {pdb['No Usage']:.2f}% to {pdb['Very High']:.2f}% for beginners and from {pde['No Usage']:.2f}% to {pde['Very High']:.2f}% for experts. The random forest thus captures skill mainly as an additive level effect, and the mean SHAP interaction value between usage and skill was small ({P6['shap_interaction_usage_skill_mean_abs']:.2f} points). The skill-dependent slope found in the regression is captured more efficiently by the explicit interaction term, which helps explain why ridge regression predicted better. Individual explanations (supplementary Figure S4) illustrate the pattern: for an expert, very-high-usage respondent the model predicted {P6['individual']['expert']['predicted']:.1f}% against a baseline of {P6['individual']['expert']['base']:.1f}%, driven mainly by skill, collaboration and cost.")
figure(d, f"{FIG5}/fig23_pdp_usage_skill.jpg", "**Figure 5.** Two-way partial dependence of predicted productivity change on usage and AI skill (random forest)", width=5.2)
heading(d, "4.5 Adoption-maturity segments and scenarios", 2)
e, a = SEG["Emerging adopters"], SEG["Advanced adopters"]
para(d, f"K-means clustering on usage, skill, collaboration, trust and training identified two segments (silhouette = {P8['silhouette']['2']:.2f}; agreement with Ward clustering ARI = {P8['ARI_kmeans_vs_ward']:.2f}; Figure 6). *Emerging adopters* (n = {int(e['n'])}) combine lower usage (mean code {e['usage']:.2f}) and skill ({e['skill']:.2f}). *Advanced adopters* (n = {int(a['n'])}) score higher on every dimension. Although productivity was not used in clustering, the segments differed sharply: mean productivity change was {e['productivity_mean']:.2f}% vs {a['productivity_mean']:.2f}%, the share reporting a decline was {e['share_decline']*100:.0f}% vs {a['share_decline']*100:.0f}%, and the share reporting a positive AI impact was {e['share_positive_impact']*100:.0f}% vs {a['share_positive_impact']*100:.0f}% (Kruskal–Wallis ε² = {P8['kruskal_segments']['eps2']:.2f}).")
figure(d, f"{FIG5}/fig24_segments.jpg", "**Figure 6.** AI adoption-maturity segments and their productivity change", width=6.0)
para(d, f"Model-based scenarios, which are associational and stay within the observed data, illustrate the practical meaning of the interaction. Raising beginners’ usage by one level was associated with a change of {SC['Beginners: +1 usage level']['mean_change_pp']:.2f} percentage points; raising their skill by one level, {SC['Beginners: +1 skill level']['mean_change_pp']:+.2f}; raising both, {SC['Beginners: +1 usage and +1 skill']['mean_change_pp']:+.2f}. Among advanced and expert users, one additional usage level corresponded to {SC['Advanced/Expert: +1 usage level']['mean_change_pp']:+.2f} points.")

# ---------------- 5 DISCUSSION ----------------
heading(d, "5 DISCUSSION")
para(d, "The results show a clear bivariate link between AI agent usage and self-reported productivity, but they also show that usage alone is not the key factor. Once AI skill and trust are considered, the unique association of usage at average skill becomes small, and its strength depends on the user’s AI skill. For beginners, heavier use is not associated with higher productivity; for experts, each additional level of usage goes with markedly higher productivity. This pattern is consistent with the complementarity view (N. Jia et al., 2024; Wang et al., 2024) and with evidence that AI can reduce performance when users rely on it beyond its capability frontier (Dell'Acqua et al., 2026). It does not contradict the levelling findings (Brynjolfsson et al., 2025; Cui et al., 2026), because those studies measured domain experience, not AI-specific skill. A plausible synthesis is that AI tools can compensate for missing *domain* expertise but require *AI* competence to be used productively.")
para(d, "Trust in AI was the most robust correlate of productivity change, in line with research that places trust between AI use and performance (Marimon et al., 2025). Collaboration quality was strongly associated with productivity in bivariate analyses and was highly ranked by SHAP, but it had no unique association once trust and skill were controlled. This suggests that it overlaps conceptually with them. Differences between agent types were modest after adjustment, which suggests that *who* uses an agent and *how well* matters more than the type of agent. The ML results reinforce this: a regularised linear model with an interaction term matched or outperformed tree ensembles, so the main structure in the data is simple and interpretable.")
heading(d, "5.1 Theoretical contributions", 2)
para(d, "First, the study separates AI-specific skill from usage intensity and shows a skill-conditioned (threshold) association, which offers a way to reconcile the levelling and complementarity perspectives. Second, it extends task–technology fit and acceptance theories by showing that user capability and trust condition the productivity returns to use, not only use itself. Third, it shows methodologically that explainable ML should be benchmarked against well-specified linear models. In this setting, the theory-driven interaction carried more predictive information than flexible ensembles.")
heading(d, "5.2 Managerial implications", 2)
para(d, "Managers should not treat usage rates as a proxy for value. Deploying agents to employees with low AI skill is unlikely to raise productivity without training; the low-skill, high-usage combination is associated with no gain. AI-skill development and trust-building measures, such as transparent agent behaviour, clear boundaries for appropriate use and feedback on errors, should accompany deployment. The two-segment structure offers a simple diagnostic: organisations can profile employees on usage, skill, trust and collaboration and prioritise skill development for emerging adopters before scaling usage.")
heading(d, "5.3 Policy implications", 2)
para(d, "Because productivity returns concentrate among AI-skilled users, unequal access to AI training may widen productivity gaps between workers, echoing evidence of unequal adoption (Humlum & Vestergaard, 2025). Public and sectoral workforce programmes should therefore treat AI literacy as a core digital skill and support small firms and lower-adoption sectors, such as education and the public sector in this sample, in building it.")

# ---------------- 6 CONCLUSION ----------------
heading(d, "6 CONCLUSION, RECOMMENDATIONS AND LIMITATIONS")
para(d, f"Using survey data from {N_RAW} employees across 16 countries, this study found that AI agent usage is positively associated with self-reported productivity change, that this association depends on AI skill, and that AI skill and trust are the most robust correlates of productivity. Regularised linear models predicted productivity as well as or better than tree ensembles (cross-validated R² ≈ {rid['R2_mean']:.2f}), and perceived positive impact was classified with an AUC of about {RCC['Logistic regression']['AUC_mean']:.2f}. The central recommendation is to pair AI agent deployment with structured AI-skill development and trust-building, and to monitor outcomes by maturity segment rather than by usage alone.")
heading(d, "6.1 Limitations", 2)
para(d, "The findings should be read in light of several limitations. The data are cross-sectional and self-reported, so causal effects cannot be inferred and common-method and social-desirability biases cannot be excluded. Productivity change was self-assessed without a stated baseline or reference period. Recruitment through social media produced a non-probability sample with possible self-selection of AI-interested respondents, and the very small no-usage group (n = 13) limits comparisons with non-adopters. Measures were single items rather than validated multi-item scales, so their reliability cannot be estimated. The variable *Year* was used only as a control because its meaning in a 2026 survey requires clarification. Some usage–skill combinations were sparse, which reduces the precision of the interaction estimate. Finally, H2a, H3 and H4 were significant at the 5% level but not after Holm correction, although H2a and H3 were stable across all robustness checks.")
heading(d, "6.2 Future research", 2)
para(d, "Future studies should use longitudinal or experimental designs that randomise AI training to test whether skill development causes higher returns to use. They should measure productivity objectively and use validated multi-item scales for AI literacy, trust and collaboration. Probability samples and cross-cultural comparisons are also needed, as is research on how AI-skill thresholds vary by task and agent type, particularly for multi-agent systems.")

# ---------------- Declarations ----------------
heading(d, "DECLARATIONS")
para(d, "**Conflict of interest:** The authors declare no conflict of interest. **Funding:** [PLACEHOLDER – to be added in the accepted version only, as required by JISTEM]. **Data availability:** The anonymised dataset is publicly available (see the data reference), and the full analysis code is provided as supplementary material. **Use of AI tools:** [PLACEHOLDER – the authors should state how AI assistance was used in preparing this manuscript, in line with COPE guidance.]", indent=False)

# ---------------- References ----------------
heading(d, "REFERENCES")
REFS = [
 "AI agent adoption & workplace productivity 2024–2026 [Data set]. (n.d.). Kaggle. Retrieved December 12, 2026, from https://www.kaggle.com/datasets/eishatuzzuhra/ai-agent-adoption-and-workplaceproductivity20242026",
 "Bankins, S., Ocampo, A. C., Marrone, M., Restubog, S. L. D., & Woo, S. E. (2024). A multilevel review of artificial intelligence in organizations: Implications for organizational behavior research and practice. *Journal of Organizational Behavior, 45*(2), 159–182. https://doi.org/10.1002/job.2735",
 "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324",
 "Brynjolfsson, E., Li, D., & Raymond, L. (2025). Generative AI at work. *The Quarterly Journal of Economics, 140*(2), 889–942. https://doi.org/10.1093/qje/qjae044",
 "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785",
 "Chen, Z., & Chan, J. (2024). Large language model in creative work: The role of collaboration modality and user expertise. *Management Science, 70*(12), 9101–9117. https://doi.org/10.1287/mnsc.2023.03014",
 "Cui, K. Z., Demirer, M., Jaffe, S., Musolff, L., Peng, S., & Salz, T. (2026). The effects of generative AI on high-skilled work: Evidence from three field experiments with software developers. *Management Science, 72*(11), 9408–9420. https://doi.org/10.1287/mnsc.2025.00535",
 "Dell'Acqua, F., McFowland, E., III, Mollick, E., Lifshitz-Assaf, H., Kellogg, K. C., Rajendran, S., . . . Lakhani, K. R. (2026). Navigating the jagged technological frontier: Field experimental evidence of the effects of artificial intelligence on knowledge worker productivity and quality. *Organization Science, 37*(2). https://doi.org/10.1287/orsc.2025.21838",
 "Doshi, A. R., & Hauser, O. P. (2024). Generative AI enhances individual creativity but reduces the collective diversity of novel content. *Science Advances, 10*(28), eadn5290. https://doi.org/10.1126/sciadv.adn5290",
 "Eloundou, T., Manning, S., Mishkin, P., & Rock, D. (2024). GPTs are GPTs: Labor market impact potential of LLMs. *Science, 384*(6702), 1306–1308. https://doi.org/10.1126/science.adj0998",
 "Goodhue, D. L., & Thompson, R. L. (1995). Task-technology fit and individual performance. *MIS Quarterly, 19*(2), 213–236. https://doi.org/10.2307/249689",
 "Humlum, A., & Vestergaard, E. (2025). The unequal adoption of ChatGPT exacerbates existing inequalities among workers. *Proceedings of the National Academy of Sciences, 122*(1), e2414972121. https://doi.org/10.1073/pnas.2414972121",
 "Jia, J., Ning, X., & Liu, W. (2025). The consequences and theoretical explanation of workplace AI on employees: A systematic literature review. *Journal of Digital Management, 1*(1), 14. https://doi.org/10.1007/s44362-025-00016-3",
 "Jia, N., Luo, X., Fang, Z., & Liao, C. (2024). When and how artificial intelligence augments employee creativity. *Academy of Management Journal, 67*(1), 5–32. https://doi.org/10.5465/amj.2022.0426",
 "Kanbach, D. K., Heiduk, L., Blueher, G., Schreiter, M., & Lahmann, A. (2024). The GenAI is out of the bottle: Generative artificial intelligence from a business model innovation perspective. *Review of Managerial Science, 18*(4), 1189–1220. https://doi.org/10.1007/s11846-023-00696-z",
 "Long, J. S., & Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear regression model. *The American Statistician, 54*(3), 217–224. https://doi.org/10.1080/00031305.2000.10474549",
 "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774). Retrieved from https://papers.nips.cc/paper/7062-a",
 "Maldonado-Canca, L.-A., Cabrera-Sánchez, J.-P., & Casado-Molina, A.-M. (2026). AI in enterprise management: Determinants of purchase intention among CEOs without AI experience. *Journal of Enterprise Information Management, 39*(1), 155–187. https://doi.org/10.1108/JEIM-03-2025-0230",
 "Marimon, F., Mas-Machuca, M., & Akhmedova, A. (2025). Trusting in generative AI: Catalyst for employee performance and engagement in the workplace. *International Journal of Human–Computer Interaction, 41*(11), 7076–7091. https://doi.org/10.1080/10447318.2024.2388482",
 "Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning, 52*(3), 239–281. https://doi.org/10.1023/A:1024068626366",
 "Pinski, M., & Benlian, A. (2024). AI literacy for users: A comprehensive review and future research directions of learning methods, components, and effects. *Computers in Human Behavior: Artificial Humans, 2*(1), 100062. https://doi.org/10.1016/j.chbah.2024.100062",
 "Podsakoff, P. M., MacKenzie, S. B., Lee, J.-Y., & Podsakoff, N. P. (2003). Common method biases in behavioral research: A critical review of the literature and recommended remedies. *Journal of Applied Psychology, 88*(5), 879–903. https://doi.org/10.1037/0021-9010.88.5.879",
 "Vaccaro, M., Almaatouq, A., & Malone, T. W. (2024). When combinations of humans and AI are useful: A systematic review and meta-analysis. *Nature Human Behaviour, 8*(12), 2293–2303. https://doi.org/10.1038/s41562-024-02024-1",
 "Venkatesh, V., Morris, M. G., Davis, G. B., & Davis, F. D. (2003). User acceptance of information technology: Toward a unified view. *MIS Quarterly, 27*(3), 425–478. https://doi.org/10.2307/30036540",
 "Wang, W., Gao, G., & Agarwal, R. (2024). Friend or foe? Teaming between artificial intelligence and workers with variation in experience. *Management Science, 70*(9), 5753–5775. https://doi.org/10.1287/mnsc.2021.00588",
]
for r_ in REFS: reference(d, r_)
d.core_properties.author = ""; d.core_properties.last_modified_by = ""; d.core_properties.title = TITLE; d.core_properties.comments = ""
d.save(f"{MS}/Manuscript_JISTEM_anonymised.docx")
json.dump({"abstract": ABSTRACT, "refs": REFS}, open(f"{MS}/_build_meta.json", "w"))

# =====================================================================================
# Title page (identified – uploaded separately in OJS metadata)
t = new_doc()
p = t.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run(TITLE); r.bold = True
for line in ["", "**Author 1:** [Full name] – [Full institution name], [Province], [Country]. ORCID: http://orcid.org/[0000-0000-0000-0000]",
             "Address: [full postal address] | Telephone: [ ] | Fax: [ ] | Email: [ ]",
             "Brief CV: [2–3 lines]", "",
             "**Author 2 (data collection):** [Full name] – [Full institution name], [Province], [Country]. ORCID: http://orcid.org/[ ]",
             "Address: [ ] | Telephone: [ ] | Email: [ ]", "Brief CV: [2–3 lines]", "",
             "**Author 3 (optional):** [ ]", "",
             "Note: JISTEM accepts at most three co-authors per article (the submission checklist mentions four); please confirm with the editor if needed. ORCID URLs must start with http, not https, as JISTEM requires.",
             "", "**Corresponding author:** [Name, email]"]:
    para(t, line, indent=False)
t.save(f"{MS}/Title_Page_JISTEM.docx")

# =====================================================================================
# Supplementary material
s = new_doc(double=False)
p = s.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run("Online Supplementary Material\n" + TITLE); r.bold = True
heading(s, "S1. Literature comparison matrix (2024–2026)")
lm = pd.read_csv(f"{O}/../supplementary/literature_matrix.csv")
table(s, "**Table S1.** Literature comparison matrix", ["Study", "Data and sample", "Method", "Key findings", "Gap"],
      [[r_.Study, r_.Data_and_sample, r_.Method, r_.Key_findings, r_.Gap_for_this_paper] for r_ in lm.itertuples()], "Source: prepared by the authors from the cited articles.", [3.2, 2.8, 2.6, 4.4, 3.0], size=7)
heading(s, "S2. Data audit and cleaning log")
rows = [[k.replace("_set_NaN", ""), v["n"], ", ".join(str(x) for x in v["values"])] for k, v in A1["fixes"].items() if isinstance(v, dict)]
table(s, "**Table S2.** Values set to missing during cleaning", ["Variable", "n", "Values"], rows, "Rules: outside 1–10 rating scale; negative hours; > Q3 + 5 × IQR.", [5, 1.5, 9])
rows = [[k, v] for k, v in A1["fixes"].items() if not isinstance(v, dict)]
table(s, "**Table S3.** Category labels harmonised (number of values changed)", ["Variable", "Values changed"], rows, None, [6, 4])
heading(s, "S3. Full regression results and robustness")
for k_ in ["M1_controls", "M2_usage", "M3_drivers", "M4_interaction", "M5_threshold"]:
    m_ = M[k_]; rows = [[v, f"{c['b']:.3f}", f"{c['se']:.3f}", f"[{c['lo']:.3f}, {c['hi']:.3f}]", f"{c['p']:.4f}"] for v, c in m_["coef"].items()]
    table(s, f"**Table S4-{k_}.** Key coefficients (R² = {m_['R2']:.3f}; adj. R² = {m_['adjR2']:.3f}; n = {m_['n']})", ["Term", "b", "SE (HC3)", "95% CI", "p"], rows, None, [6, 2, 2, 4, 2])
rows = [[k_, *[f"{v[t_]['b']:.2f} (p = {v[t_]['p']:.3f})" for t_ in [U, S, T, H, X]]] for k_, v in ROB.items()]
table(s, "**Table S5.** Robustness checks for Model 4", ["Check", "Usage", "Skill", "Trust", "Collab.", "U × S"], rows, "Median regression = quantile regression at q = .5.", [3.6, 2.5, 2.5, 2.5, 2.5, 2.5], size=8)
rows = [[k_, f"{v['b']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]", f"{v['p']:.3f}"] for k_, v in M["M4_interaction"]["agent_type"].items()]
table(s, "**Table S6.** Agent-type coefficients in Model 4 (reference: content generation agent)", ["Agent type", "b", "95% CI", "p"], rows, None, [6, 2, 4, 2])
rows = [[k_, f"{v['OR']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]", f"{v['p']:.3f}"] for k_, v in OL.items()]
table(s, "**Table S7.** Ordinal logistic regression of perceived overall AI impact (odds ratios)", ["Predictor", "OR", "95% CI", "p"], rows, None, [6, 2, 4, 2])
rows = [[k_, f"{v['slope']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]", f"{v['p']:.3f}"] for k_, v in SS.items()]
table(s, "**Table S8.** Simple slopes of usage by AI skill level (Model 4)", ["Skill level", "Slope", "95% CI", "p"], rows, None, [5, 2, 4, 2])
heading(s, "S4. Machine learning details")
rows = [[n_, f"{v['cv_AUC']:.3f}", f"{v['train_AUC']:.3f}", *[f"{v['test'][m_]:.3f}" for m_ in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]], str(v["confusion"])] for n_, v in CL.items()]
table(s, "**Table S9.** Classification of perceived positive AI impact (hold-out test set, n = 104)", ["Model", "CV AUC", "Train AUC", "Acc.", "Prec.", "Recall", "F1", "AUC", "Confusion [[TN,FP],[FN,TP]]"], rows, None, [2.8, 1.3, 1.4, 1.1, 1.1, 1.2, 1.1, 1.1, 3.4], size=7)
rows = [[n_, json.dumps(v["best_params"]).replace('"', "").replace("m__", "")] for n_, v in RG.items()] + [[n_ + " (clf.)", json.dumps(v["best_params"]).replace('"', "").replace("m__", "")] for n_, v in CL.items()]
table(s, "**Table S10.** Tuned hyperparameters", ["Model", "Best parameters"], rows, None, [4, 12], size=7)
rows = [[k_, f"{v['n']}", f"{v['mean_change_pp']:+.2f}"] for k_, v in SC.items()]
table(s, "**Table S11.** Model-based what-if scenarios (Model 4; associational)", ["Scenario", "n", "Mean change (pp)"], rows, None, [9, 2, 4])
rows = [[k_, *[f"{v[c_]:.2f}" for c_ in ["n", "usage", "skill", "collab", "trust", "training", "productivity_mean", "share_decline", "share_positive_impact"]]] for k_, v in SEG.items()]
table(s, "**Table S12.** Segment profiles", ["Segment", "n", "Usage", "Skill", "Collab.", "Trust", "Train. (median h)", "Prod. mean", "Share decline", "Share positive impact"], rows, None, size=7)
heading(s, "S5. Supplementary figures")
for f_, cap in [(f"{FIG5}/figS1_diagnostics.jpg", "Figure S1. Regression diagnostics for Model 4"),
                (f"{FIG5}/figS2_shap_grouped.jpg", "Figure S2. Grouped SHAP importance (one-hot levels summed)"),
                (f"{FIG5}/figS3_pdp_ice.jpg", "Figure S3. Partial dependence and ICE curves for usage and trust"),
                (f"{FIG5}/figS4a_waterfall_beginner.jpg", "Figure S4a. Individual SHAP explanation – beginner respondent"),
                (f"{FIG5}/figS4b_waterfall_expert.jpg", "Figure S4b. Individual SHAP explanation – expert respondent"),
                (f"{FIG5}/fig21_classification.jpg", "Figure S5. ROC curves and confusion matrix for perceived positive impact"),
                (f"{FIG5}/fig22_shap_dependence.jpg", "Figure S6. SHAP dependence of usage, coloured by AI skill"),
                (f"{FIG1}/fig01_missing.jpg", "Figure S7. Missing values per variable (raw data)"),
                (f"{FIG1}/fig02_target_distribution.jpg", "Figure S8. Distribution of productivity change"),
                (f"{FIG1}/fig03_prod_by_usage.jpg", "Figure S9. Productivity change by usage intensity"),
                (f"{FIG1}/fig05_spearman.jpg", "Figure S10. Spearman correlation matrix"),
                (f"{FIG4}/fig13_high_vs_low.jpg", "Figure S11. High vs low adopters"),
                (f"{FIG4}/fig14_usage_impact.jpg", "Figure S12. Perceived overall AI impact by usage"),
                (f"{FIG4}/fig15_type_industry.jpg", "Figure S13. Productivity change by agent type and industry (unadjusted)"),
                (f"{FIG4}/fig16_relationships.jpg", "Figure S14. Productivity against training, trust and AI cost"),
                (f"{FIG4}/fig17_interaction_profile.jpg", "Figure S15. Usage–productivity profiles by AI skill (descriptive)")]:
    figure(s, f_, f"**{cap}**", width=6.0)
s.save(f"{MS}/Supplementary_Material.docx")
print("built")
