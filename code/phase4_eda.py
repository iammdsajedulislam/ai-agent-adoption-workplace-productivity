"""
Phase 4 – Comprehensive exploratory data analysis
Input : cleaned_phase1.csv (output of phase1_audit_eda.py)
Usage : python phase4_eda.py <cleaned_csv> <output_dir>
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
import plotly.express as px

SRC, OUT = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
PAL, LIGHT, RED = "#2a5c8a", "#c9d9ea", "#b23a3a"
df = pd.read_csv(SRC)
Y = "Productivity_Change_Percent"
df = df[df[Y].notna()].copy()            # analysis sample: outcome observed
N = len(df)
ORD = {
 "AI_Agent_Usage": ["No Usage","Low","Moderate","High","Very High"],
 "AI_Skill_Level": ["Beginner","Intermediate","Advanced","Expert"],
 "Human_AI_Collaboration": ["Low","Moderate","High","Excellent"],
 "Overall_AI_Impact": ["Negative","Neutral","Positive","Highly Positive"],
 "Workload_Level": ["Low","Moderate","High","Very High"],
 "Job_Risk_Level": ["Low","Moderate","High","Very High"],
 "Company_Size": ["Small (1-50)","Medium (51-250)","Large (251-1000)","Enterprise (1000+)"],
 "Age_Group": ["18-24","25-34","35-44","45-54","55+"],
}
res = {"N_analysis": N}
def save(f, name):
    f.tight_layout(); f.savefig(os.path.join(FIG, name), format="jpg", dpi=300); plt.close(f)
def ci_mean(x, a=.05):
    x = x.dropna(); m = x.mean(); h = stats.t.ppf(1-a/2, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return m, m-h, m+h

# ---------- 1. Frequency distributions of categorical variables ----------
cats = ["AI_Agent_Usage","AI_Skill_Level","Human_AI_Collaboration","Overall_AI_Impact",
        "Workload_Level","Job_Risk_Level","Company_Size","Age_Group"]
f, axs = plt.subplots(2, 4, figsize=(12, 6))
for a, c in zip(axs.ravel(), cats):
    v = df[c].value_counts().reindex(ORD[c]); a.bar(range(len(v)), v.values, color=PAL)
    a.set_xticks(range(len(v))); a.set_xticklabels(v.index, rotation=35, ha="right", fontsize=7)
    a.set_title(c.replace("_", " "), fontsize=9)
    for i, n in enumerate(v.values): a.text(i, n, int(n) if n == n else 0, ha="center", va="bottom", fontsize=7)
f.suptitle(f"Frequency distributions of ordinal variables (N = {N})"); save(f, "fig10_freq_ordinal.jpg")

f, axs = plt.subplots(1, 3, figsize=(13, 5))
for a, c in zip(axs, ["Industry","Job_Role","AI_Agent_Type"]):
    v = df[c].value_counts().sort_values(); a.barh(v.index, v.values, color=PAL); a.set_title(c.replace("_", " "))
    a.tick_params(axis="y", labelsize=7)
f.suptitle("Frequency distributions of nominal variables"); save(f, "fig11_freq_nominal.jpg")

# ---------- 2. Distributions of numeric variables ----------
NUM = ["Tasks_Automated","Hours_Saved_Per_Week",Y,"Training_Hours","Monthly_AI_Cost","Job_Satisfaction","Trust_in_AI","Error_Rate"]
f, axs = plt.subplots(2, 4, figsize=(12, 5.5))
for a, c in zip(axs.ravel(), NUM):
    sns.histplot(df[c].dropna(), bins=25, kde=True, color=PAL, ax=a); a.set_title(c.replace("_", " "), fontsize=9)
    a.set_xlabel(""); a.set_ylabel("")
f.suptitle("Distributions of numeric variables after cleaning (histogram + KDE)"); save(f, "fig12_numeric_dist.jpg")

# ---------- 3. High vs low adopters (Mann–Whitney U, rank-biserial r) ----------
df["Adopter_Group"] = np.where(df.AI_Agent_Usage.isin(["High","Very High"]), "High adopters",
                       np.where(df.AI_Agent_Usage.isin(["No Usage","Low"]), "Low/non adopters", "Moderate"))
hl = df[df.Adopter_Group != "Moderate"]
mw = []
for c in [Y,"Hours_Saved_Per_Week","Job_Satisfaction","Trust_in_AI","Error_Rate","Training_Hours"]:
    a = hl.loc[hl.Adopter_Group=="High adopters", c].dropna(); b = hl.loc[hl.Adopter_Group=="Low/non adopters", c].dropna()
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r_rb = 1 - 2*U/(len(a)*len(b))                     # rank-biserial (negative = high > low with this sign)
    mw.append({"variable": c, "n_high": len(a), "median_high": a.median(), "n_low": len(b), "median_low": b.median(),
               "U": U, "p": p, "rank_biserial_r": -r_rb})
mw = pd.DataFrame(mw); mw.round(4).to_csv(os.path.join(OUT, "table_high_vs_low_adopters.csv"), index=False)

f, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for a, c in zip(axs, [Y,"Hours_Saved_Per_Week","Error_Rate"]):
    sns.violinplot(data=hl, x="Adopter_Group", y=c, order=["Low/non adopters","High adopters"], palette=[LIGHT, PAL],
                   inner="quartile", cut=0, ax=a, hue="Adopter_Group", legend=False)
    a.set_xlabel(""); a.set_title(c.replace("_", " "), fontsize=9); a.set_ylabel("")
f.suptitle("High (High/Very High) vs low (No/Low) AI agent adopters"); save(f, "fig13_high_vs_low.jpg")

# ---------- 4. Chi-square: usage × overall impact; skill × usage ----------
def chi(a, b):
    t = pd.crosstab(df[a], df[b]).reindex(index=ORD.get(a), columns=ORD.get(b)).fillna(0)
    chi2, p, dof, exp = stats.chi2_contingency(t)
    V = np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
    return t, {"pair": f"{a} x {b}", "chi2": chi2, "dof": dof, "p": p, "cramers_V": V,
               "share_expected_lt5": float((exp < 5).mean())}
chis = []
for a, b in [("AI_Agent_Usage","Overall_AI_Impact"),("AI_Skill_Level","AI_Agent_Usage"),
             ("Human_AI_Collaboration","Overall_AI_Impact"),("AI_Skill_Level","Overall_AI_Impact")]:
    t, r = chi(a, b); chis.append(r)
pd.DataFrame(chis).round(4).to_csv(os.path.join(OUT, "table_chisquare.csv"), index=False)

t = pd.crosstab(df.AI_Agent_Usage, df.Overall_AI_Impact, normalize="index").reindex(index=ORD["AI_Agent_Usage"], columns=ORD["Overall_AI_Impact"])
f, ax = plt.subplots(figsize=(7.5, 3.8))
t.plot(kind="barh", stacked=True, ax=ax, color=["#b23a3a","#d9d9d9","#8fb3d9","#2a5c8a"], width=.75)
ax.set_xlabel("Share of respondents"); ax.set_ylabel("AI agent usage"); ax.legend(title="Overall AI impact", fontsize=7, bbox_to_anchor=(1, 1), frameon=False)
ax.set_title("Perceived overall AI impact by usage intensity")
save(f, "fig14_usage_impact.jpg")

# ---------- 5. Agent type, industry, company size ----------
f, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for a, c in zip(axs, ["AI_Agent_Type","Industry"]):
    g = df.groupby(c)[Y]; s = g.agg(["mean","sem","count"]).sort_values("mean")
    a.barh(s.index, s["mean"], xerr=1.96*s["sem"], color=PAL, ecolor="grey", capsize=2)
    a.axvline(df[Y].mean(), color=RED, ls="--", lw=.8); a.set_xlabel("Mean productivity change (%) ± 95% CI")
    a.tick_params(axis="y", labelsize=8); a.set_title(c.replace("_", " "))
f.suptitle("Productivity change by AI agent type and industry (red line = sample mean)"); save(f, "fig15_type_industry.jpg")

# Kruskal + Dunn-style pairwise (Mann–Whitney, Holm) for agent type
types = [t for t in df.AI_Agent_Type.unique() if t != "No Agent"]
pairs = []
for i, a in enumerate(types):
    for b in types[i+1:]:
        p = stats.mannwhitneyu(df.loc[df.AI_Agent_Type==a, Y], df.loc[df.AI_Agent_Type==b, Y])[1]; pairs.append((a, b, p))
pairs = sorted(pairs, key=lambda x: x[2]); m = len(pairs)
holm = [(a, b, p, min(1, max((m-k)*pp for k, (_, _, pp) in enumerate(pairs[:i+1])))) for i, (a, b, p) in enumerate(pairs)]
pd.DataFrame(holm, columns=["type_a","type_b","p_raw","p_holm"]).to_csv(os.path.join(OUT, "table_agent_type_pairwise.csv"), index=False)

# ---------- 6. Feature relationships: training, trust, cost vs productivity by skill ----------
f, axs = plt.subplots(1, 3, figsize=(12, 3.9))
for a, c in zip(axs, ["Training_Hours","Trust_in_AI","Monthly_AI_Cost"]):
    for lvl, col in zip(ORD["AI_Skill_Level"], ["#c9d9ea","#8fb3d9","#4a7fb5","#1b3d5f"]):
        d = df[df.AI_Skill_Level == lvl]
        a.scatter(d[c], d[Y], s=7, alpha=.5, color=col, label=lvl)
    sns.regplot(data=df, x=c, y=Y, scatter=False, lowess=True, color=RED, ax=a)
    a.set_xlabel(c.replace("_", " ")); a.set_ylabel("Productivity change (%)" if c == "Training_Hours" else "")
axs[0].legend(title="AI skill", fontsize=7, frameon=False)
f.suptitle("Productivity change against training, trust and AI spend (LOWESS, coloured by AI skill)"); save(f, "fig16_relationships.jpg")

# Interaction preview: slope of productivity on usage within each skill level (OLS on ordinal codes)
sl = []
for lvl in ORD["AI_Skill_Level"]:
    d = df[df.AI_Skill_Level == lvl][["AI_Agent_Usage_ord", Y]].dropna()
    r = stats.linregress(d.AI_Agent_Usage_ord, d[Y]); sl.append({"skill": lvl, "n": len(d), "slope_per_usage_level": r.slope,
          "ci_low": r.slope - 1.96*r.stderr, "ci_high": r.slope + 1.96*r.stderr, "p": r.pvalue})
sl = pd.DataFrame(sl); sl.round(4).to_csv(os.path.join(OUT, "table_usage_slope_by_skill.csv"), index=False)
f, ax = plt.subplots(figsize=(6.5, 3.8))
for lvl, col in zip(ORD["AI_Skill_Level"], ["#8fb3d9","#4a7fb5","#2a5c8a","#1b3d5f"]):
    g = df[df.AI_Skill_Level == lvl].groupby("AI_Agent_Usage_ord")[Y].agg(["mean","count"])
    g = g[g["count"] >= 5]
    ax.plot(g.index, g["mean"], marker="o", color=col, label=lvl)
ax.set_xticks(range(5)); ax.set_xticklabels(ORD["AI_Agent_Usage"]); ax.set_ylabel("Mean productivity change (%)")
ax.set_xlabel("AI agent usage intensity"); ax.legend(title="AI skill", fontsize=8, frameon=False)
ax.set_title("Usage–productivity profiles by AI skill level (cells n ≥ 5)")
save(f, "fig17_interaction_profile.jpg")

# ---------- 7. Secondary target analysis ----------
f, axs = plt.subplots(1, 2, figsize=(10, 3.8))
sns.boxplot(data=df, x="Overall_AI_Impact", y=Y, order=ORD["Overall_AI_Impact"], color=LIGHT, fliersize=2, ax=axs[0])
axs[0].set_xlabel("Overall AI impact"); axs[0].set_ylabel("Productivity change (%)")
sns.boxplot(data=df, x="AI_Agent_Usage", y="Job_Satisfaction", order=ORD["AI_Agent_Usage"], color=LIGHT, fliersize=2, ax=axs[1])
axs[1].set_xlabel("AI agent usage"); axs[1].tick_params(axis="x", rotation=20)
f.suptitle("Secondary outcomes: perceived impact vs measured change; job satisfaction by usage"); save(f, "fig18_secondary.jpg")

# ---------- 8. Country / region ----------
reg = {"United States":"North America","Canada":"North America","Mexico":"Latin America","Brazil":"Latin America",
       "United Kingdom":"Europe","Germany":"Europe","France":"Europe","Netherlands":"Europe",
       "India":"South Asia","Pakistan":"South Asia","Singapore":"East & SE Asia/Oceania","Japan":"East & SE Asia/Oceania",
       "Australia":"East & SE Asia/Oceania","United Arab Emirates":"Middle East & Africa","South Africa":"Middle East & Africa","Nigeria":"Middle East & Africa"}
df["Region"] = df.Country.map(reg)
assert df.Region.notna().all()
rk = stats.kruskal(*[g[Y].values for _, g in df.groupby("Region")])
res["region_kruskal"] = {"H": rk.statistic, "p": rk.pvalue}
res["region_n"] = df.Region.value_counts().to_dict()

# ---------- 9. Interactive Plotly chart (HTML) ----------
fig = px.box(df, x="AI_Agent_Usage", y=Y, color="AI_Skill_Level", points="all",
             category_orders={"AI_Agent_Usage": ORD["AI_Agent_Usage"], "AI_Skill_Level": ORD["AI_Skill_Level"]},
             hover_data=["Job_Role","Industry","AI_Agent_Type","Country"],
             labels={Y: "Productivity change (%)", "AI_Agent_Usage": "AI agent usage"},
             title="Interactive: productivity change by usage intensity and AI skill")
fig.write_html(os.path.join(OUT, "interactive_usage_skill.html"), include_plotlyjs="cdn")

# ---------- 10. Summary numbers ----------
for c in ["AI_Agent_Usage","AI_Skill_Level"]:
    res[f"mean_ci_by_{c}"] = {l: [round(v, 2) for v in ci_mean(df.loc[df[c]==l, Y])] + [int((df[c]==l).sum())] for l in ORD[c]}
res["share_negative"] = float((df[Y] < 0).mean())
res["share_negative_by_usage"] = df.groupby("AI_Agent_Usage")[Y].apply(lambda s: round((s < 0).mean(), 3)).reindex(ORD["AI_Agent_Usage"]).to_dict()
res["jonckheere_proxy_spearman_usage"] = stats.spearmanr(df.AI_Agent_Usage_ord, df[Y])._asdict()
json.dump(res, open(os.path.join(OUT, "phase4_summary.json"), "w"), indent=1, default=float)
df.to_csv(os.path.join(OUT, "analysis_sample.csv"), index=False)
print(json.dumps(res, indent=1, default=float)); print(mw.round(3).to_string()); print(pd.DataFrame(chis).round(4).to_string()); print(sl.round(3).to_string())
print(pd.DataFrame(holm, columns=["a","b","p","holm"]).head(6).to_string())
print(df.groupby("AI_Agent_Type")[Y].agg(["count","mean"]).round(2).sort_values("mean").to_string())
print(df.groupby("Region")[Y].agg(["count","mean"]).round(2).to_string())
