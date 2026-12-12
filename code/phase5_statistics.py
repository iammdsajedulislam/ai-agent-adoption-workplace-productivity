"""
Phase 5 – Hypothesis tests, regression models, assumption checks, robustness.
Usage: python phase5_statistics.py <analysis_sample.csv> <raw_csv> <output_dir>
"""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
SRC, RAW, OUT = sys.argv[1:4]; FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
df = load(SRC); R = {"N": len(df)}
rng = np.random.default_rng(42)

# ---------- 1. Bivariate: Spearman with bootstrap 95% CI ----------
def boot_rho(x, y, B=2000):
    d = pd.concat([x, y], axis=1).dropna().values; n = len(d); r0 = stats.spearmanr(d[:, 0], d[:, 1])
    bs = [stats.spearmanr(*d[rng.integers(0, n, n)].T)[0] for _ in range(B)]
    return r0[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5), r0[1], n
sp = {}
for c in ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Trust_in_AI","Human_AI_Collaboration_ord","Training_Hours"]:
    r, lo, hi, p, n = boot_rho(df[c], df[Y]); sp[c] = dict(rho=r, ci_low=lo, ci_high=hi, p=p, n=n)
R["spearman"] = sp

# Jonckheere–Terpstra trend test (usage groups ordered), normal approximation with ties ignored
def jonckheere(groups):
    J = 0
    for i in range(len(groups)):
        for j in range(i+1, len(groups)):
            a, b = groups[i], groups[j]; J += sum((b[:, None] > a).sum(axis=0)) + 0.5*sum((b[:, None] == a).sum(axis=0))
    ns = np.array([len(g) for g in groups]); N = ns.sum()
    mu = (N**2 - (ns**2).sum())/4; var = (N**2*(2*N+3) - (ns**2*(2*ns+3)).sum())/72
    z = (J - mu)/np.sqrt(var); return J, z, 2*(1-stats.norm.cdf(abs(z)))
g = [df.loc[df.AI_Agent_Usage == l, Y].values for l in ORD["AI_Agent_Usage"]]
J, z, p = jonckheere(g); R["jonckheere_usage"] = dict(J=J, z=z, p=p)
gs = [df.loc[df.AI_Skill_Level == l, Y].values for l in ORD["AI_Skill_Level"]]
J, z, p = jonckheere(gs); R["jonckheere_skill"] = dict(J=J, z=z, p=p)

# ---------- 2. Regression models (OLS, HC3) ----------
d = df.copy()
for c in ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Trust_in_AI","Human_AI_Collaboration_ord","Training_Hours"]:
    d[c + "_c"] = d[c] - d[c].mean()
d["log_cost"] = np.log1p(d.Monthly_AI_Cost); d["log_train_c"] = np.log1p(d.Training_Hours) - np.log1p(d.Training_Hours).mean()
d["Beginner"] = (d.AI_Skill_Level == "Beginner").astype(int)
need = [Y,"AI_Agent_Usage_ord","AI_Skill_Level_ord","Trust_in_AI","Human_AI_Collaboration_ord","Training_Hours",
        "Monthly_AI_Cost","Company_Size_ord","Age_Group_ord","Workload_Level_ord","Year","AI_Agent_Type","Industry","Job_Role","Region"]
cc = d.dropna(subset=need).copy(); R["N_complete_case"] = len(cc)
ctrl = "C(Year) + Company_Size_ord + Age_Group_ord + Workload_Level_ord + C(Industry) + C(Job_Role) + C(Region)"
F = {
 "M1_controls": f"{Y} ~ {ctrl}",
 "M2_usage": f"{Y} ~ AI_Agent_Usage_ord_c + {ctrl}",
 "M3_drivers": f"{Y} ~ AI_Agent_Usage_ord_c + AI_Skill_Level_ord_c + Trust_in_AI_c + Human_AI_Collaboration_ord_c + log_train_c + log_cost + C(AI_Agent_Type, Treatment('Content Generation Agent')) + {ctrl}",
 "M4_interaction": f"{Y} ~ AI_Agent_Usage_ord_c * AI_Skill_Level_ord_c + Trust_in_AI_c + Human_AI_Collaboration_ord_c + log_train_c + log_cost + C(AI_Agent_Type, Treatment('Content Generation Agent')) + {ctrl}",
 "M5_threshold": f"{Y} ~ AI_Agent_Usage_ord_c * Beginner + AI_Skill_Level_ord_c + Trust_in_AI_c + Human_AI_Collaboration_ord_c + log_train_c + log_cost + C(AI_Agent_Type, Treatment('Content Generation Agent')) + {ctrl}",
}
fits = {k: smf.ols(f, cc).fit(cov_type="HC3") for k, f in F.items()}
key = ["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c","log_train_c","log_cost",
       "AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c","AI_Agent_Usage_ord_c:Beginner","Beginner"]
models = {}
for k, m in fits.items():
    ci = m.conf_int()
    models[k] = {"R2": m.rsquared, "adjR2": m.rsquared_adj, "AIC": m.aic, "n": int(m.nobs), "df_model": m.df_model,
                 "coef": {v: dict(b=m.params[v], se=m.bse[v], lo=ci.loc[v, 0], hi=ci.loc[v, 1], p=m.pvalues[v]) for v in key if v in m.params}}
# agent-type coefficients in M4
m4 = fits["M4_interaction"]
models["M4_interaction"]["agent_type"] = {v.split("[T.")[1].rstrip("]"): dict(b=m4.params[v], lo=m4.conf_int().loc[v, 0], hi=m4.conf_int().loc[v, 1], p=m4.pvalues[v])
                                          for v in m4.params.index if v.startswith("C(AI_Agent_Type")}
# joint Wald test for agent type in M4
names = [v for v in m4.params.index if v.startswith("C(AI_Agent_Type")]
w = m4.wald_test(" = 0, ".join(names) + " = 0", scalar=True); models["M4_interaction"]["agent_type_wald"] = dict(F=float(w.statistic), p=float(w.pvalue), df=len(names))
# hierarchical increments (nested F on non-robust fits)
def incr(a, b):
    fa = smf.ols(F[a], cc).fit(); fb = smf.ols(F[b], cc).fit(); t = sm.stats.anova_lm(fa, fb)
    return dict(dR2=fb.rsquared - fa.rsquared, F=t["F"].iloc[1], p=t["Pr(>F)"].iloc[1])
R["increments"] = {"M1->M2": incr("M1_controls","M2_usage"), "M2->M3": incr("M2_usage","M3_drivers"), "M3->M4": incr("M3_drivers","M4_interaction")}
# standardized betas for M4 continuous key predictors
sdY = cc[Y].std()
R["std_beta_M4"] = {v: m4.params[v]*cc[v].std()/sdY for v in ["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c","log_train_c","log_cost"]}
# simple slopes of usage at each skill level (from M4)
b = m4.params; V = m4.cov_params(); ms = d.AI_Skill_Level_ord.mean()
ss = {}
for i, l in enumerate(ORD["AI_Skill_Level"]):
    s = i - ms; est = b["AI_Agent_Usage_ord_c"] + s*b["AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"]
    se = np.sqrt(V.loc["AI_Agent_Usage_ord_c","AI_Agent_Usage_ord_c"] + s**2*V.loc["AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c","AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"]
                 + 2*s*V.loc["AI_Agent_Usage_ord_c","AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"])
    ss[l] = dict(slope=est, lo=est-1.96*se, hi=est+1.96*se, p=2*(1-stats.norm.cdf(abs(est/se))))
R["simple_slopes_M4"] = ss
m5 = fits["M5_threshold"]
R["threshold_M5"] = dict(slope_nonbeginner=m5.params["AI_Agent_Usage_ord_c"],
                         slope_beginner=m5.params["AI_Agent_Usage_ord_c"] + m5.params["AI_Agent_Usage_ord_c:Beginner"],
                         diff=m5.params["AI_Agent_Usage_ord_c:Beginner"], diff_p=m5.pvalues["AI_Agent_Usage_ord_c:Beginner"],
                         diff_lo=m5.conf_int().loc["AI_Agent_Usage_ord_c:Beginner", 0], diff_hi=m5.conf_int().loc["AI_Agent_Usage_ord_c:Beginner", 1])
R["models"] = models

# ---------- 3. Assumption checks (M4) ----------
ols4 = smf.ols(F["M4_interaction"], cc).fit()
bp = het_breuschpagan(ols4.resid, ols4.model.exog); jb = stats.jarque_bera(ols4.resid)
try: rs = linear_reset(ols4, power=2, use_f=True); reset = dict(F=float(rs.fvalue), p=float(rs.pvalue))
except Exception as e: reset = str(e)
X = cc[["AI_Agent_Usage_ord","AI_Skill_Level_ord","Trust_in_AI","Human_AI_Collaboration_ord"]].assign(log_train=np.log1p(cc.Training_Hours), log_cost=np.log1p(cc.Monthly_AI_Cost),
        size=cc.Company_Size_ord, age=cc.Age_Group_ord, workload=cc.Workload_Level_ord, year=cc.Year)
Xc = sm.add_constant(X); vif = {c: variance_inflation_factor(Xc.values, i) for i, c in enumerate(Xc.columns) if c != "const"}
infl = ols4.get_influence(); cook = infl.cooks_distance[0]
R["assumptions_M4"] = dict(breusch_pagan_LM=bp[0], breusch_pagan_p=bp[1], jarque_bera=jb[0], jarque_bera_p=jb[1],
                           skew_resid=float(stats.skew(ols4.resid)), kurt_resid=float(stats.kurtosis(ols4.resid)),
                           reset=reset, vif=vif, max_vif=max(vif.values()), n_cooks_gt_4n=int((cook > 4/len(cc)).sum()), max_cook=float(cook.max()),
                           durbin_watson=float(sm.stats.durbin_watson(ols4.resid)))
f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(ols4.fittedvalues, ols4.resid, s=6, alpha=.5, color="#2a5c8a"); ax[0].axhline(0, color="k", lw=.7)
ax[0].set_xlabel("Fitted values"); ax[0].set_ylabel("Residuals"); ax[0].set_title("Residuals vs fitted")
sm.qqplot(ols4.resid, line="s", ax=ax[1], markersize=2); ax[1].set_title("Normal Q–Q of residuals")
f.suptitle("Regression diagnostics for Model 4"); f.tight_layout(); f.savefig(os.path.join(FIG, "figS1_diagnostics.jpg"), dpi=300); plt.close(f)

# ---------- 4. Ordinal logistic regression: Overall_AI_Impact ----------
oc = cc.copy(); oc["impact"] = pd.Categorical(oc.Overall_AI_Impact, categories=ORD["Overall_AI_Impact"], ordered=True)
Xo = oc[["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c","log_train_c"]].assign(
     log_cost=oc.log_cost, size=oc.Company_Size_ord, age=oc.Age_Group_ord, workload=oc.Workload_Level_ord, year=oc.Year - 2025)
om = OrderedModel(oc["impact"], Xo, distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
oci = om.conf_int()
R["ordinal_logit"] = {v: dict(OR=float(np.exp(om.params[v])), lo=float(np.exp(oci.loc[v, 0])), hi=float(np.exp(oci.loc[v, 1])), p=float(om.pvalues[v]))
                      for v in Xo.columns}
R["ordinal_logit_pseudoR2"] = float(om.prsquared) if hasattr(om, "prsquared") else None
# proportional-odds check: compare coefficients of cumulative binary logits
po = {}
for cut in [1, 2, 3]:
    yb = (oc.impact.cat.codes >= cut).astype(int); lm = sm.Logit(yb, sm.add_constant(Xo)).fit(disp=False)
    po[f">= {ORD['Overall_AI_Impact'][cut]}"] = {v: float(lm.params[v]) for v in ["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c"]}
R["proportional_odds_check"] = po

# ---------- 5. Hypothesis decisions with Holm correction ----------
m2c, m3c, m4c = (models[k]["coef"] for k in ["M2_usage","M3_drivers","M4_interaction"])
# Each hypothesis is tested in the model designed for it: H1 in M2 (usage net of controls),
# H2a–c in M3 (unique association net of usage and the other drivers), H3 in M4, H4 = joint Wald in M3.
names3 = [v for v in fits["M3_drivers"].params.index if v.startswith("C(AI_Agent_Type")]
w3 = fits["M3_drivers"].wald_test(" = 0, ".join(names3) + " = 0", scalar=True)
models["M3_drivers"]["agent_type_wald"] = dict(F=float(w3.statistic), p=float(w3.pvalue), df=len(names3))
hyp = {"H1 usage (M2)": m2c["AI_Agent_Usage_ord_c"]["p"], "H2a skill (M3)": m3c["AI_Skill_Level_ord_c"]["p"],
       "H2b trust (M3)": m3c["Trust_in_AI_c"]["p"], "H2c collaboration (M3)": m3c["Human_AI_Collaboration_ord_c"]["p"],
       "H3 usage x skill (M4)": m4c["AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"]["p"], "H4 agent type (Wald, M3)": float(w3.pvalue)}
rej, padj, _, _ = multipletests(list(hyp.values()), method="holm")
R["hypotheses_holm"] = {k: dict(p=p, p_holm=pa, supported_at_05=bool(r)) for (k, p), pa, r in zip(hyp.items(), padj, rej)}

# ---------- 6. Robustness ----------
rob = {}
def m4_on(data, label, formula=F["M4_interaction"]):
    m = smf.ols(formula, data.dropna(subset=need)).fit(cov_type="HC3")
    rob[label] = {v: dict(b=m.params[v], p=m.pvalues[v]) for v in ["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c","AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"]}
    rob[label]["R2"] = m.rsquared; rob[label]["n"] = int(m.nobs)
# (a) restore 18 flagged extreme values from raw data
raw = pd.read_csv(RAW); dd = d.copy()
for c in ["Trust_in_AI","Job_Satisfaction","Training_Hours","Tasks_Automated","Monthly_AI_Cost","Error_Rate",Y]:
    dd[c] = dd["Record_ID"].map(raw.set_index("Record_ID")[c])
dd = dd[dd.Training_Hours >= 0]   # negative hours cannot be logged
dd["log_cost"] = np.log1p(dd.Monthly_AI_Cost); dd["log_train_c"] = np.log1p(dd.Training_Hours) - np.log1p(dd.Training_Hours).mean()
for c in ["Trust_in_AI"]: dd[c + "_c"] = dd[c] - dd[c].mean()
m4_on(dd, "restored_extremes")
# (b) winsorised outcome 1/99
dw = d.copy(); lo, hi = dw[Y].quantile([.01, .99]); dw[Y] = dw[Y].clip(lo, hi); m4_on(dw, "winsorised_outcome")
# (c) without Year
m4_on(d, "without_year", F["M4_interaction"].replace("C(Year) + ", ""))
# (d) median-imputed predictors (full N)
di = d.copy()
for c in ["Trust_in_AI","Training_Hours","Monthly_AI_Cost","Age_Group_ord"]: di[c] = di[c].fillna(di[c].median())
di["Trust_in_AI_c"] = di.Trust_in_AI - di.Trust_in_AI.mean(); di["log_cost"] = np.log1p(di.Monthly_AI_Cost)
di["log_train_c"] = np.log1p(di.Training_Hours) - np.log1p(di.Training_Hours).mean(); m4_on(di, "median_imputed")
# (e) quantile (median) regression
qr = smf.quantreg(F["M4_interaction"], cc).fit(q=.5)
rob["median_regression"] = {v: dict(b=qr.params[v], p=qr.pvalues[v]) for v in ["AI_Agent_Usage_ord_c","AI_Skill_Level_ord_c","Trust_in_AI_c","Human_AI_Collaboration_ord_c","AI_Agent_Usage_ord_c:AI_Skill_Level_ord_c"]}
R["robustness"] = rob

# ---------- 7. Common-method variance: Harman single-factor (PCA on self-report items) ----------
items = cc[["AI_Agent_Usage_ord","AI_Skill_Level_ord","Human_AI_Collaboration_ord","Trust_in_AI","Job_Satisfaction","Workload_Level_ord",
            "Job_Risk_Level_ord","Overall_AI_Impact_ord", Y,"Hours_Saved_Per_Week","Tasks_Automated","Error_Rate","Training_Hours"]].dropna()
z = (items - items.mean())/items.std(); ev = np.linalg.eigvalsh(np.corrcoef(z.T.values))[::-1]
R["harman_first_factor_share"] = float(ev[0]/ev.sum()); R["harman_n_items"] = items.shape[1]

json.dump(R, open(os.path.join(OUT, "phase5_results.json"), "w"), indent=1, default=float)
# Main regression table CSV
rows = []
for k in ["M1_controls","M2_usage","M3_drivers","M4_interaction"]:
    for v, c in models[k]["coef"].items(): rows.append(dict(model=k, term=v, **c))
    rows.append(dict(model=k, term="R2", b=models[k]["R2"])); rows.append(dict(model=k, term="adjR2", b=models[k]["adjR2"]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_regression_models.csv"), index=False)
with open(os.path.join(OUT, "model4_full_summary.txt"), "w") as fh: fh.write(str(m4.summary()))
print(json.dumps({k: R[k] for k in ["N_complete_case","jonckheere_usage","increments","simple_slopes_M4","threshold_M5","hypotheses_holm","harman_first_factor_share"]}, indent=1, default=float))
for k in ["M1_controls","M2_usage","M3_drivers","M4_interaction","M5_threshold"]:
    print(k, round(models[k]["R2"], 3), round(models[k]["adjR2"], 3)); [print("   ", v, {a: round(x, 4) for a, x in c.items()}) for v, c in models[k]["coef"].items()]
print("agent", {k: (round(v["b"], 2), round(v["p"], 3)) for k, v in models["M4_interaction"]["agent_type"].items()}, models["M4_interaction"]["agent_type_wald"])
print("assump", {k: v for k, v in R["assumptions_M4"].items() if k != "vif"}, {k: round(v, 2) for k, v in R["assumptions_M4"]["vif"].items()})
print("std beta", {k: round(v, 3) for k, v in R["std_beta_M4"].items()})
print("ologit", {k: {a: round(x, 3) for a, x in v.items()} for k, v in R["ordinal_logit"].items()})
print("po", R["proportional_odds_check"])
for k, v in rob.items(): print("rob", k, {a: (round(x["b"], 3), round(x["p"], 4)) if isinstance(x, dict) else round(x, 3) for a, x in v.items()})
print("spearman", {k: {a: round(x, 3) for a, x in v.items()} for k, v in sp.items()})
