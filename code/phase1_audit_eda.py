"""
Phase 1 – Data audit, cleaning and initial EDA
AI Agent Adoption & Workplace Productivity (2024–2026)
Usage: python phase1_audit_eda.py <path_to_csv> <output_dir>
Outputs: cleaned CSV, audit log, descriptive tables, 300-dpi JPG figures (JISTEM format).
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats

SRC, OUT = sys.argv[1], sys.argv[2]
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "figure.dpi": 100,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
PAL = "#2a5c8a"
raw = pd.read_csv(SRC)
df = raw.copy()
log = {"n_raw": raw.shape, "fixes": {}}

# ---------- 1. Harmonise categorical labels ----------
for c in df.select_dtypes(exclude="number").columns:
    df[c] = df[c].str.strip()
maps = {
 "Country": {"U.K.":"United Kingdom","UK":"United Kingdom","united kingdom":"United Kingdom",
             "United States of America":"United States","united states":"United States",
             "PAKISTAN":"Pakistan","canada":"Canada"},
 "Industry": {"Telecom":"Telecommunications","technology":"Technology","IT / Technology":"Technology",
              "finance & banking":"Finance & Banking","Banking & Finance":"Finance & Banking",
              "Retail and E-commerce":"Retail & E-commerce","Retail":"Retail & E-commerce",
              "manufacturing":"Manufacturing","Professional Services":"Consulting & Professional Services"},
 "Company_Size": {"Mid-size (51-250)":"Medium (51-250)","Medium":"Medium (51-250)","Large":"Large (251-1000)",
                  "small (1-50)":"Small (1-50)","Small":"Small (1-50)","enterprise (1000+)":"Enterprise (1000+)",
                  "Large Enterprise (1000+)":"Enterprise (1000+)","Enterprise":"Enterprise (1000+)"},
 "Job_Role": {"Finance Analyst":"Financial Analyst","Human Resources Specialist":"HR Specialist",
              "SWE":"Software Engineer","Software Developer":"Software Engineer",
              "Project manager":"Project Manager","Sales":"Sales Representative"},
 "Age_Group": {"45–54":"45-54","25–34":"25-34","35 to 44":"35-44","45 to 54":"45-54"},
 "AI_Skill_Level": {"Mid":"Intermediate","Novice":"Beginner","Adv.":"Advanced"},
 "Human_AI_Collaboration": {"Medium":"Moderate"},
}
title_cols = ["AI_Agent_Usage","AI_Agent_Type","AI_Skill_Level","Workload_Level",
              "Human_AI_Collaboration","Job_Risk_Level","Overall_AI_Impact"]
for c in title_cols:
    df[c] = df[c].str.lower().str.title().str.replace("& ", "& ", regex=False)
df["AI_Agent_Type"] = df["AI_Agent_Type"].str.replace("And", "and")
for c, m in maps.items():
    before = df[c].copy(); df[c] = df[c].replace(m)
    log["fixes"][c] = int((before != df[c]).sum())

# ---------- 2. Impossible / implausible numeric values -> NaN (flagged) ----------
rules = {
 "Trust_in_AI": lambda s: (s < 1) | (s > 10),          # 1–10 scale
 "Job_Satisfaction": lambda s: (s < 1) | (s > 10),     # 1–10 scale (0 occurs once)
 "Training_Hours": lambda s: s < 0,                    # negative hours impossible
}
# Extreme values far outside the bulk (likely decimal-shift / entry errors). Threshold = Q3 + 5*IQR
for c in ["Tasks_Automated","Training_Hours","Monthly_AI_Cost","Error_Rate","Productivity_Change_Percent"]:
    q1, q3 = df[c].quantile([.25, .75]); hi = q3 + 5*(q3-q1)
    prev = rules.get(c)
    rules[c] = (lambda s, hi=hi, prev=prev: (s > hi) | (prev(s) if prev else False))
flags = pd.DataFrame(index=df.index)
for c, f in rules.items():
    m = f(df[c]).fillna(False)
    flags[c] = m
    log["fixes"][c + "_set_NaN"] = {"n": int(m.sum()), "values": sorted(df.loc[m, c].tolist())}
    df.loc[m, c] = np.nan
df["n_flagged_values"] = flags.sum(axis=1)

# ---------- 3. Ordinal encodings ----------
ORD = {
 "AI_Agent_Usage": ["No Usage","Low","Moderate","High","Very High"],
 "AI_Skill_Level": ["Beginner","Intermediate","Advanced","Expert"],
 "Workload_Level": ["Low","Moderate","High","Very High"],
 "Human_AI_Collaboration": ["Low","Moderate","High","Excellent"],
 "Job_Risk_Level": ["Low","Moderate","High","Very High"],
 "Overall_AI_Impact": ["Negative","Neutral","Positive","Highly Positive"],
 "Company_Size": ["Small (1-50)","Medium (51-250)","Large (251-1000)","Enterprise (1000+)"],
 "Age_Group": ["18-24","25-34","35-44","45-54","55+"],
}
for c, lv in ORD.items():
    bad = set(df[c].dropna().unique()) - set(lv)
    assert not bad, (c, bad)
    df[c + "_ord"] = df[c].map({v: i for i, v in enumerate(lv)})

df.to_csv(os.path.join(OUT, "cleaned_phase1.csv"), index=False)
log["missing_after_cleaning"] = df[raw.columns].isna().sum()[lambda s: s > 0].to_dict()
log["complete_cases"] = int(df[raw.columns].notna().all(axis=1).sum())
json.dump(log, open(os.path.join(OUT, "audit_log.json"), "w"), indent=1, default=str)

# ---------- 4. Descriptive statistics ----------
NUM = ["Tasks_Automated","Hours_Saved_Per_Week","Productivity_Change_Percent","Training_Hours",
       "Monthly_AI_Cost","Job_Satisfaction","Trust_in_AI","Error_Rate"]
desc = df[NUM].describe().T
desc["skew"] = df[NUM].skew(); desc["kurtosis"] = df[NUM].kurt()
desc["shapiro_p"] = [stats.shapiro(df[c].dropna())[1] for c in NUM]
desc.round(3).to_csv(os.path.join(OUT, "table_descriptives.csv"))
freq = {c: df[c].value_counts(dropna=False) for c in
        ["Year","Industry","Company_Size","Job_Role","Age_Group","AI_Agent_Usage","AI_Agent_Type",
         "AI_Skill_Level","Workload_Level","Human_AI_Collaboration","Job_Risk_Level","Overall_AI_Impact","Country"]}
with open(os.path.join(OUT, "table_frequencies.txt"), "w") as fh:
    for c, v in freq.items(): fh.write(f"\n== {c} ==\n{v.to_string()}\n")

Y = "Productivity_Change_Percent"
def grp(col):
    g = df.groupby(col, observed=True)[Y]
    t = g.agg(n="count", mean="mean", sd="std", median="median")
    samples = [s.dropna().values for _, s in g]
    H, p = stats.kruskal(*samples); N = sum(len(s) for s in samples); k = len(samples)
    eps2 = (H - k + 1) / (N - k)   # epsilon-squared effect size
    return t, H, p, eps2
grp_rows = []
for col in ["AI_Agent_Usage","AI_Skill_Level","Human_AI_Collaboration","Year","Company_Size",
            "Industry","Job_Role","Age_Group","AI_Agent_Type","Workload_Level"]:
    t, H, p, e = grp(col)
    grp_rows.append({"factor": col, "k": len(t), "H": round(H, 2), "p": p, "epsilon_sq": round(e, 3)})
pd.DataFrame(grp_rows).to_csv(os.path.join(OUT, "table_kruskal_productivity.csv"), index=False)

# Spearman correlation matrix (ordinal + numeric)
CORR = ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Human_AI_Collaboration_ord","Trust_in_AI","Training_Hours",
        "Tasks_Automated","Hours_Saved_Per_Week","Monthly_AI_Cost","Error_Rate","Job_Satisfaction",
        "Workload_Level_ord","Job_Risk_Level_ord","Year",Y]
rho = df[CORR].corr("spearman"); rho.round(3).to_csv(os.path.join(OUT, "table_spearman.csv"))

# ---------- 5. Figures (300 dpi JPG) ----------
def save(f, name):
    f.tight_layout(); f.savefig(os.path.join(FIG, name), format="jpg", dpi=300); plt.close(f)

# Fig 1 missingness
f, ax = plt.subplots(figsize=(7, 3.6))
miss = raw.isna().sum().sort_values(); miss = miss[miss > 0]
ax.barh(miss.index, miss.values, color=PAL); ax.set_xlabel("Missing values (n)")
ax.set_title("Missing values per variable (raw data, N = 523)")
for i, v in enumerate(miss.values): ax.text(v + .2, i, f"{v} ({v/len(raw):.1%})", va="center", fontsize=8)
save(f, "fig01_missing.jpg")

# Fig 2 target distribution
f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
sns.histplot(df[Y].dropna(), bins=35, kde=True, color=PAL, ax=ax[0])
ax[0].axvline(0, color="k", ls="--", lw=.8); ax[0].set_xlabel("Productivity change (%)"); ax[0].set_ylabel("Employees")
stats.probplot(df[Y].dropna(), dist="norm", plot=ax[1]); ax[1].set_title("Normal Q–Q plot")
ax[1].get_lines()[0].set_markerfacecolor(PAL); ax[1].get_lines()[0].set_markersize(3)
f.suptitle("Distribution of the primary outcome: self-reported productivity change (%)")
save(f, "fig02_target_distribution.jpg")

# Fig 3 productivity by adoption intensity
f, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x="AI_Agent_Usage", y=Y, order=ORD["AI_Agent_Usage"], color="#c9d9ea", fliersize=2, ax=ax)
sns.pointplot(data=df, x="AI_Agent_Usage", y=Y, order=ORD["AI_Agent_Usage"], color="#b23a3a",
              errorbar=("ci", 95), markers="D", linestyles="", ax=ax)
ax.axhline(0, color="k", ls=":", lw=.8)
ax.set_xlabel("AI agent usage intensity"); ax.set_ylabel("Productivity change (%)")
ax.set_title("Productivity change by AI agent usage intensity\n(boxes = IQR; red diamonds = mean ± 95% CI)")
save(f, "fig03_prod_by_usage.jpg")

# Fig 4 usage x skill heatmap (moderation preview)
pv = df.pivot_table(index="AI_Skill_Level", columns="AI_Agent_Usage", values=Y, aggfunc="mean").reindex(
     index=ORD["AI_Skill_Level"], columns=ORD["AI_Agent_Usage"])
cnt = df.pivot_table(index="AI_Skill_Level", columns="AI_Agent_Usage", values=Y, aggfunc="count").reindex(
     index=ORD["AI_Skill_Level"], columns=ORD["AI_Agent_Usage"])
ann = pv.round(1).astype(str) + "\n(n=" + cnt.fillna(0).astype(int).astype(str) + ")"
f, ax = plt.subplots(figsize=(7.5, 4))
sns.heatmap(pv, annot=ann, fmt="", cmap="Blues", cbar_kws={"label": "Mean productivity change (%)"}, ax=ax, annot_kws={"fontsize": 8})
ax.set_xlabel("AI agent usage intensity"); ax.set_ylabel("AI skill level")
ax.set_title("Mean productivity change by usage intensity × AI skill level")
save(f, "fig04_usage_skill_heatmap.jpg")

# Fig 5 correlation heatmap
f, ax = plt.subplots(figsize=(8.5, 7))
lab = [c.replace("_ord", "").replace("_", " ") for c in CORR]
mask = np.triu(np.ones_like(rho, dtype=bool), 1)
sns.heatmap(rho, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, xticklabels=lab, yticklabels=lab,
            annot_kws={"fontsize": 7}, ax=ax, cbar_kws={"label": "Spearman ρ"})
ax.set_title("Spearman correlation matrix (pairwise complete observations)")
save(f, "fig05_spearman.jpg")

# Fig 6 trend by year
f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
yr = df.groupby("Year")[Y].agg(["mean", "sem", "count"])
ax[0].errorbar(yr.index, yr["mean"], yerr=1.96*yr["sem"], marker="o", color=PAL, capsize=4)
ax[0].set_xticks(yr.index); ax[0].set_ylabel("Mean productivity change (%)"); ax[0].set_title("Productivity (mean ± 95% CI)")
ct = pd.crosstab(df.Year, df.AI_Agent_Usage, normalize="index")[ORD["AI_Agent_Usage"]]
ct.plot(kind="bar", stacked=True, ax=ax[1], colormap="Blues", width=.7, edgecolor="grey", lw=.3)
ax[1].set_ylabel("Share of respondents"); ax[1].set_title("Usage intensity mix"); ax[1].tick_params(axis="x", rotation=0)
ax[1].legend(fontsize=7, bbox_to_anchor=(1, 1), frameon=False)
f.suptitle("Survey-year comparison (pooled cross-sections, not a panel)")
save(f, "fig06_year_trend.jpg")

# Fig 7 collaboration / trust
f, ax = plt.subplots(1, 2, figsize=(9, 3.8))
sns.boxplot(data=df, x="Human_AI_Collaboration", y=Y, order=ORD["Human_AI_Collaboration"], color="#c9d9ea", fliersize=2, ax=ax[0])
ax[0].set_xlabel("Human–AI collaboration quality"); ax[0].set_ylabel("Productivity change (%)")
sns.regplot(data=df, x="Trust_in_AI", y=Y, x_jitter=.25, scatter_kws={"s": 8, "alpha": .4, "color": PAL},
            line_kws={"color": "#b23a3a"}, lowess=True, ax=ax[1])
ax[1].set_xlabel("Trust in AI (1–10)"); ax[1].set_ylabel("")
f.suptitle("Productivity change by collaboration quality and trust in AI (LOWESS fit)")
save(f, "fig07_collab_trust.jpg")

# Fig 8 subgroup heterogeneity: job role
f, ax = plt.subplots(figsize=(7.5, 5))
o = df.groupby("Job_Role")[Y].median().sort_values().index
sns.boxplot(data=df, y="Job_Role", x=Y, order=o, color="#c9d9ea", fliersize=2, ax=ax)
ax.axvline(0, color="k", ls=":", lw=.8); ax.set_ylabel(""); ax.set_xlabel("Productivity change (%)")
ax.set_title("Productivity change by job role (sorted by median)")
save(f, "fig08_role.jpg")

# Fig 9 outlier screening of numeric variables (raw)
f, axs = plt.subplots(2, 4, figsize=(10, 5))
for a, c in zip(axs.ravel(), NUM):
    sns.boxplot(y=raw[c], ax=a, color="#c9d9ea", fliersize=2); a.set_title(c.replace("_", " "), fontsize=8); a.set_ylabel("")
f.suptitle("Raw distributions and outlier screening of numeric variables (before cleaning)")
save(f, "fig09_outliers_raw.jpg")
print(json.dumps(log, indent=1, default=str))
print(pd.DataFrame(grp_rows).to_string())
print(desc.round(2).to_string())
print(rho[Y].round(2).sort_values().to_string())
