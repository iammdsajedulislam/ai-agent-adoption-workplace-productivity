"""
Phase 8 – AI adoption-maturity segmentation and model-based what-if scenarios.
Usage: python phase8_segmentation.py <analysis_sample.csv> <output_dir>
Clustering uses ONLY adoption/capability variables (not the outcome); productivity is profiled afterwards.
"""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
SRC, OUT = sys.argv[1:3]; FIG = os.path.join(OUT, "figures")
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
df = load(SRC); R = {}
SEG = ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Human_AI_Collaboration_ord","Trust_in_AI","Training_Hours"]
Z = df[SEG].copy(); Z["Training_Hours"] = np.log1p(Z.Training_Hours)
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Z))
sil = {}
for k in range(2, 8):
    lab = KMeans(k, n_init=50, random_state=42).fit_predict(Z); sil[k] = silhouette_score(Z, lab)
R["silhouette"] = sil
k = 3 if sil[3] >= max(sil.values()) - 0.03 else max(sil, key=sil.get)   # prefer an interpretable 3-level maturity solution if within 0.03 of best
R["k_chosen"] = k
km = KMeans(k, n_init=50, random_state=42).fit(Z); lab = km.labels_
hc = AgglomerativeClustering(k, linkage="ward").fit_predict(Z); R["ARI_kmeans_vs_ward"] = adjusted_rand_score(lab, hc)
# order clusters by mean usage+skill → maturity labels
df["cluster"] = lab
order = df.groupby("cluster")[["AI_Agent_Usage_ord","AI_Skill_Level_ord"]].mean().sum(1).sort_values().index
names = {3: ["Emerging adopters","Developing adopters","Advanced adopters"], 2: ["Emerging adopters","Advanced adopters"]}.get(k, [f"Segment {i+1}" for i in range(k)])
df["Segment"] = df.cluster.map({c: names[i] for i, c in enumerate(order)})
prof = df.groupby("Segment").agg(n=(Y, "size"), usage=("AI_Agent_Usage_ord","mean"), skill=("AI_Skill_Level_ord","mean"), collab=("Human_AI_Collaboration_ord","mean"),
                                 trust=("Trust_in_AI","mean"), training=("Training_Hours","median"), productivity_mean=(Y, "mean"), productivity_median=(Y, "median"),
                                 share_decline=(Y, lambda s: (s < 0).mean()), hours_saved=("Hours_Saved_Per_Week","median"), job_sat=("Job_Satisfaction","mean"),
                                 share_positive_impact=("Overall_AI_Impact", lambda s: s.isin(["Positive","Highly Positive"]).mean())).reindex(names)
prof.round(3).to_csv(os.path.join(OUT, "table_segments.csv")); R["profiles"] = prof.round(3).to_dict(orient="index")
H, p = stats.kruskal(*[g[Y].values for _, g in df.groupby("Segment")]); n = len(df)
R["kruskal_segments"] = dict(H=H, p=p, eps2=(H - k + 1)/(n - k))
# composition by role/industry top differences
R["segment_by_agent_type"] = pd.crosstab(df.AI_Agent_Type, df.Segment, normalize="columns").round(3)[names].to_dict()
pca = PCA(2).fit(Z); P = pca.transform(Z); R["pca_var"] = pca.explained_variance_ratio_.tolist()
f, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for nm, col in zip(names, ["#8fb3d9", "#4a7fb5", "#1b3d5f"]):
    m = (df.Segment == nm).values; ax[0].scatter(P[m, 0], P[m, 1], s=9, alpha=.6, color=col, label=f"{nm} (n={m.sum()})")
ax[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); ax[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("Segments in principal-component space")
data = [df.loc[df.Segment == nm, Y] for nm in names]
ax[1].boxplot(data, tick_labels=[s.replace(" adopters", "") for s in names], patch_artist=True, boxprops=dict(facecolor="#c9d9ea"), medianprops=dict(color="#b23a3a"))
ax[1].axhline(0, color="k", ls=":", lw=.8); ax[1].set_ylabel("Productivity change (%)"); ax[1].set_title("Productivity change by segment (not used in clustering)")
f.suptitle("AI adoption-maturity segments (k-means on usage, skill, collaboration, trust, training)"); f.tight_layout()
f.savefig(os.path.join(FIG, "fig24_segments.jpg"), dpi=300); plt.close(f)

# What-if scenarios from regression Model 4 (associational, ceteris paribus within the observed support)
d = df.copy()
for c in ["AI_Agent_Usage_ord","AI_Skill_Level_ord","Trust_in_AI","Human_AI_Collaboration_ord"]: d[c + "_c"] = d[c] - d[c].mean()
d["log_cost"] = np.log1p(d.Monthly_AI_Cost); d["log_train_c"] = np.log1p(d.Training_Hours) - np.log1p(d.Training_Hours).mean()
f4 = (f"{Y} ~ AI_Agent_Usage_ord_c * AI_Skill_Level_ord_c + Trust_in_AI_c + Human_AI_Collaboration_ord_c + log_train_c + log_cost + "
      "C(AI_Agent_Type) + C(Year) + Company_Size_ord + Age_Group_ord + Workload_Level_ord + C(Industry) + C(Job_Role) + C(Region)")
m = smf.ols(f4, d).fit(); base = d.dropna(subset=["Trust_in_AI","Training_Hours","Monthly_AI_Cost","Age_Group_ord"]).copy()
mu, ms = df.AI_Agent_Usage_ord.mean(), df.AI_Skill_Level_ord.mean()
def scen(mask, du=0, ds=0):
    s = base[mask].copy(); p0 = m.predict(s)
    s["AI_Agent_Usage_ord_c"] = (s.AI_Agent_Usage_ord + du).clip(0, 4) - mu; s["AI_Skill_Level_ord_c"] = (s.AI_Skill_Level_ord + ds).clip(0, 3) - ms
    return dict(n=int(mask.sum()), mean_change_pp=float((m.predict(s) - p0).mean()))
R["scenarios"] = {
 "Beginners: +1 usage level": scen(base.AI_Skill_Level_ord == 0, du=1),
 "Beginners: +1 skill level": scen(base.AI_Skill_Level_ord == 0, ds=1),
 "Beginners: +1 usage and +1 skill": scen(base.AI_Skill_Level_ord == 0, du=1, ds=1),
 "Advanced/Expert: +1 usage level": scen(base.AI_Skill_Level_ord >= 2, du=1),
 "Low adopters (No/Low usage): +1 skill level": scen(base.AI_Agent_Usage_ord <= 1, ds=1),
}
json.dump(R, open(os.path.join(OUT, "phase8_results.json"), "w"), indent=1, default=float)
df[["Record_ID","Segment"]].to_csv(os.path.join(OUT, "segment_membership.csv"), index=False)
print(json.dumps({k: R[k] for k in ["silhouette","k_chosen","ARI_kmeans_vs_ward","kruskal_segments","scenarios"]}, indent=1, default=float)); print(prof.round(2).to_string())
