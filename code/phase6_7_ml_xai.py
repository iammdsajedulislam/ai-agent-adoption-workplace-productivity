"""
Phases 6–7 – Machine learning pipeline and explainable AI.
Usage: python phase6_7_ml_xai.py <analysis_sample.csv> <output_dir>
Design: stratified 80/20 hold-out; 5-fold CV grid search on the training set; repeated 5×5 CV for model comparison
with the Nadeau–Bengio corrected resampled t-test; all imputation/encoding/scaling inside sklearn Pipelines (no leakage).
"""
import sys, os, json, warnings, time; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from xgboost import XGBRegressor, XGBClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
from scipy import stats
import shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
SRC, OUT = sys.argv[1:3]; FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
SEED = 42; R = {}
df = load(SRC)

def prep(num, cat, scale=True):
    nt = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(nt), num),
                              ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)],
                             verbose_feature_names_out=False)
# Interaction feature for linear models (usage × skill), computed from raw ordinal codes (row-wise → no leakage)
df["Usage_x_Skill"] = df.AI_Agent_Usage_ord * df.AI_Skill_Level_ord
for c in NUM_B + ["Usage_x_Skill"]: df[c] = df[c].astype(float)

# ======================= REGRESSION =======================
X = df[NUM_A + CAT_A + ["Usage_x_Skill"]]; y = df[Y]
strat = df.AI_Agent_Usage_ord.clip(1, 4)          # merge 'No Usage' with 'Low' for stratification
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=SEED, stratify=strat)
R["split"] = dict(n_train=len(Xtr), n_test=len(Xte))
NUM_LIN = NUM_A + ["Usage_x_Skill"]
regs = {
 "Baseline (mean)": (DummyRegressor(), {}, NUM_A, True),
 "Linear regression": (LinearRegression(), {}, NUM_LIN, True),
 "Ridge": (Ridge(), {"m__alpha": [0.1, 1, 3, 10, 30, 100]}, NUM_LIN, True),
 "Lasso": (Lasso(max_iter=20000), {"m__alpha": [0.01, 0.03, 0.1, 0.3, 1]}, NUM_LIN, True),
 "Random forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1), {"m__n_estimators": [500], "m__max_depth": [None, 8], "m__min_samples_leaf": [2, 5, 10], "m__max_features": [0.33, 0.6]}, NUM_A, False),
 "Gradient boosting": (GradientBoostingRegressor(random_state=SEED), {"m__n_estimators": [200, 400], "m__learning_rate": [0.03, 0.06], "m__max_depth": [2, 3], "m__subsample": [0.8]}, NUM_A, False),
 "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=4, verbosity=0), {"m__n_estimators": [300, 600], "m__learning_rate": [0.03], "m__max_depth": [2, 3, 4], "m__subsample": [0.8], "m__colsample_bytree": [0.7], "m__reg_lambda": [1, 5]}, NUM_A, False),
 "CatBoost": (CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=4), {"m__iterations": [500], "m__learning_rate": [0.03, 0.06], "m__depth": [3, 4, 6]}, NUM_A, False),
}
cv5 = KFold(5, shuffle=True, random_state=SEED)
def metrics_reg(yt, yp, p):
    r2 = r2_score(yt, yp); n = len(yt)
    return dict(R2=r2, MAE=mean_absolute_error(yt, yp), RMSE=np.sqrt(mean_squared_error(yt, yp)))
reg_res, best_reg = {}, {}
for name, (est, grid, num, scale) in regs.items():
    t0 = time.time()
    pipe = Pipeline([("prep", prep(num, CAT_A, scale)), ("m", est)])
    gs = GridSearchCV(pipe, grid or {"m__fit_intercept": [True]} if name == "Linear regression" else grid or {}, cv=cv5, scoring="r2", n_jobs=1 if "Cat" in name else 4)
    gs.fit(Xtr[num + CAT_A], ytr)
    yp_tr = gs.predict(Xtr[num + CAT_A]); yp = gs.predict(Xte[num + CAT_A])
    p = gs.best_estimator_.named_steps["prep"].transform(Xtr[num + CAT_A].iloc[:2]).shape[1]
    reg_res[name] = dict(cv_R2=gs.best_score_, cv_R2_sd=float(gs.cv_results_["std_test_score"][gs.best_index_]), best_params={k: str(v) for k, v in gs.best_params_.items()},
                         train=metrics_reg(ytr, yp_tr, p), test=metrics_reg(yte, yp, p), n_features=p, secs=time.time()-t0)
    best_reg[name] = (gs.best_estimator_, num)
    print(name, round(gs.best_score_, 3), {k: round(v, 3) for k, v in reg_res[name]["test"].items()}, flush=True)
R["regression"] = reg_res

# Repeated 5×5 CV (outer) of tuned configurations + corrected resampled t-test vs Linear regression
rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
rep = {}
for name in ["Linear regression", "Ridge", "Random forest", "Gradient boosting", "XGBoost", "CatBoost"]:
    est, num = best_reg[name]
    sc = cross_validate(est, X[num + CAT_A], y, cv=rkf, scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"), n_jobs=1 if "Cat" in name else 4)
    rep[name] = dict(r2=sc["test_r2"], mae=-sc["test_neg_mean_absolute_error"], rmse=-sc["test_neg_root_mean_squared_error"])
def nb_ttest(a, b, n_train, n_test):
    d = a - b; k = len(d); var = d.var(ddof=1); t = d.mean()/np.sqrt((1/k + n_test/n_train)*var)
    return d.mean(), t, 2*stats.t.sf(abs(t), k-1)
ntr, nte = int(len(X)*.8), len(X) - int(len(X)*.8)
R["repeated_cv"] = {n: dict(R2_mean=v["r2"].mean(), R2_sd=v["r2"].std(), MAE_mean=v["mae"].mean(), RMSE_mean=v["rmse"].mean(),
                            vs_linear=dict(zip(["dR2", "t", "p"], nb_ttest(v["r2"], rep["Linear regression"]["r2"], ntr, nte))) if n != "Linear regression" else None)
                    for n, v in rep.items()}
print(json.dumps(R["repeated_cv"], indent=0, default=float), flush=True)

# Model B (adds mechanism variables) – decomposition only, with CatBoost & linear
XB = df[NUM_B + CAT_A + ["Usage_x_Skill"]]
for name, est, num, scale in [("Linear regression", LinearRegression(), NUM_B + ["Usage_x_Skill"], True),
                              ("CatBoost", CatBoostRegressor(random_seed=SEED, verbose=0, iterations=500, learning_rate=.03, depth=4, thread_count=4), NUM_B, False)]:
    sc = cross_validate(Pipeline([("prep", prep(num, CAT_A, scale)), ("m", est)]), XB[num + CAT_A], y, cv=rkf, scoring="r2", n_jobs=1 if "Cat" in name else 4)
    R.setdefault("modelB", {})[name] = dict(R2_mean=sc["test_score"].mean(), R2_sd=sc["test_score"].std())
# Leakage / overfitting checks
R["leakage_checks"] = {
  "excluded_from_ModelA": ["Tasks_Automated","Hours_Saved_Per_Week","Error_Rate","Job_Satisfaction","Overall_AI_Impact","Job_Risk_Level","Record_ID"],
  "preprocessing_inside_pipeline": True,
  "train_test_gap_R2": {n: v["train"]["R2"] - v["test"]["R2"] for n, v in reg_res.items()},
}
# Label-permutation sanity check on the selected model: R2 should collapse to ≤ 0
sel_name = max([n for n in R["repeated_cv"]], key=lambda n: R["repeated_cv"][n]["R2_mean"])
R["selected_regression_model"] = sel_name
est, num = best_reg[sel_name]
yperm = pd.Series(np.random.default_rng(SEED).permutation(y.values))
R["leakage_checks"]["permuted_label_R2"] = float(cross_validate(est, X[num + CAT_A], yperm, cv=cv5, scoring="r2")["test_score"].mean())

# ======================= CLASSIFICATION =======================
df["Impact_Positive"] = df.Overall_AI_Impact.isin(["Positive", "Highly Positive"]).astype(int)
yc = df.Impact_Positive; R["class_balance"] = float(yc.mean())
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X, yc, test_size=.2, random_state=SEED, stratify=yc)
clfs = {
 "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), {}, NUM_A, True),
 "Logistic regression": (LogisticRegression(max_iter=5000), {"m__C": [0.03, 0.1, 0.3, 1, 3]}, NUM_LIN, True),
 "Decision tree": (DecisionTreeClassifier(random_state=SEED), {"m__max_depth": [3, 4, 5, 6], "m__min_samples_leaf": [5, 10, 20]}, NUM_A, False),
 "Random forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1), {"m__n_estimators": [500], "m__max_depth": [None, 8], "m__min_samples_leaf": [2, 5, 10], "m__max_features": [0.33, 0.6]}, NUM_A, False),
 "SVM (RBF)": (SVC(probability=True, random_state=SEED), {"m__C": [0.3, 1, 3, 10], "m__gamma": ["scale", 0.01, 0.03]}, NUM_LIN, True),
 "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=4, verbosity=0, eval_metric="logloss"), {"m__n_estimators": [300, 600], "m__learning_rate": [0.03], "m__max_depth": [2, 3, 4], "m__subsample": [0.8], "m__colsample_bytree": [0.7]}, NUM_A, False),
 "CatBoost": (CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=4), {"m__iterations": [500], "m__learning_rate": [0.03, 0.06], "m__depth": [3, 4, 6]}, NUM_A, False),
}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED); cl_res, best_clf = {}, {}
for name, (est, grid, num, scale) in clfs.items():
    gs = GridSearchCV(Pipeline([("prep", prep(num, CAT_A, scale)), ("m", est)]), grid or {}, cv=skf, scoring="roc_auc", n_jobs=1 if "Cat" in name else 4)
    gs.fit(Xc_tr[num + CAT_A], yc_tr)
    pr = gs.predict_proba(Xc_te[num + CAT_A])[:, 1]; pl = (pr >= .5).astype(int)
    cl_res[name] = dict(cv_AUC=gs.best_score_, best_params={k: str(v) for k, v in gs.best_params_.items()},
                        test=dict(Accuracy=accuracy_score(yc_te, pl), Precision=precision_score(yc_te, pl, zero_division=0), Recall=recall_score(yc_te, pl),
                                  F1=f1_score(yc_te, pl), ROC_AUC=roc_auc_score(yc_te, pr) if name != "Baseline (majority)" else 0.5),
                        confusion=confusion_matrix(yc_te, pl).tolist(),
                        train_AUC=roc_auc_score(yc_tr, gs.predict_proba(Xc_tr[num + CAT_A])[:, 1]) if name != "Baseline (majority)" else 0.5)
    best_clf[name] = (gs.best_estimator_, num, pr)
    print(name, round(gs.best_score_, 3), {k: round(v, 3) for k, v in cl_res[name]["test"].items()}, flush=True)
R["classification"] = cl_res
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED); repc = {}
for name in ["Logistic regression", "Random forest", "SVM (RBF)", "XGBoost", "CatBoost"]:
    est, num, _ = best_clf[name]
    repc[name] = cross_validate(est, X[num + CAT_A], yc, cv=rskf, scoring="roc_auc", n_jobs=1 if "Cat" in name else 4)["test_score"]
R["repeated_cv_classification"] = {n: dict(AUC_mean=v.mean(), AUC_sd=v.std(),
    vs_logistic=dict(zip(["dAUC", "t", "p"], nb_ttest(v, repc["Logistic regression"], ntr, nte))) if n != "Logistic regression" else None) for n, v in repc.items()}
sel_clf = max(repc, key=lambda n: repc[n].mean()); R["selected_classifier"] = sel_clf

# ROC + confusion matrix figure
f, ax = plt.subplots(1, 2, figsize=(9.5, 4))
for name in ["Logistic regression", "Random forest", "SVM (RBF)", "XGBoost", "CatBoost"]:
    fpr, tpr, _ = roc_curve(yc_te, best_clf[name][2]); ax[0].plot(fpr, tpr, lw=1.3, label=f"{name} (AUC = {cl_res[name]['test']['ROC_AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("ROC curves (hold-out test set)")
cm = np.array(cl_res[sel_clf]["confusion"]); ax[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax[1].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=12)
ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1]); ax[1].set_xticklabels(["Pred. not positive", "Pred. positive"]); ax[1].set_yticklabels(["Not positive", "Positive"])
ax[1].set_title(f"Confusion matrix – {sel_clf}")
f.suptitle("Classification of perceived positive AI impact"); f.tight_layout(); f.savefig(os.path.join(FIG, "fig21_classification.jpg"), dpi=300); plt.close(f)

# Regression comparison figure
f, ax = plt.subplots(figsize=(7, 3.6))
names = list(R["repeated_cv"]); m = [R["repeated_cv"][n]["R2_mean"] for n in names]; s = [R["repeated_cv"][n]["R2_sd"] for n in names]
o = np.argsort(m); ax.barh(np.array(names)[o], np.array(m)[o], xerr=np.array(s)[o], color="#2a5c8a", ecolor="grey", capsize=3)
ax.set_xlabel("Out-of-fold R² (mean ± SD, repeated 5×5 CV)"); ax.set_title("Regression model comparison (Model A, antecedents only)")
f.tight_layout(); f.savefig(os.path.join(FIG, "fig19_model_comparison.jpg"), dpi=300); plt.close(f)

# ======================= XAI (Phase 7) =======================
# SHAP on the best tree ensemble (for non-linear attribution) – fitted on training data, explained on test data
tree_names = ["Random forest", "Gradient boosting", "XGBoost", "CatBoost"]
xai_name = max(tree_names, key=lambda n: R["repeated_cv"][n]["R2_mean"]); R["xai_model"] = xai_name
pipe, num = best_reg[xai_name]; pre = pipe.named_steps["prep"]; mdl = pipe.named_steps["m"]
fn = list(pre.get_feature_names_out())
Xt_te = pd.DataFrame(pre.transform(Xte[num + CAT_A]), columns=fn); Xt_tr = pd.DataFrame(pre.transform(Xtr[num + CAT_A]), columns=fn)
expl = shap.TreeExplainer(mdl); sv = expl(Xt_te)
def pretty(c):
    if c in NICE: return NICE[c]
    for p in CAT_A:
        if c.startswith(p + "_"): return f"{p.replace('_', ' ')}: {c[len(p)+1:]}"
    return c
sv.feature_names = [pretty(c) for c in fn]
mean_abs = pd.Series(np.abs(sv.values).mean(0), index=sv.feature_names).sort_values(ascending=False)
# group one-hot features back to their parent variable
grp = {}
for c, v in zip(fn, np.abs(sv.values).mean(0)):
    parent = next((p for p in CAT_A if c.startswith(p + "_")), c); grp[NICE.get(parent, parent.replace("_", " "))] = grp.get(NICE.get(parent, parent.replace("_", " ")), 0) + v
grp = pd.Series(grp).sort_values(ascending=False)
R["shap_mean_abs_top15"] = mean_abs.head(15).to_dict(); R["shap_grouped"] = grp.to_dict()
shap.plots.beeswarm(sv, max_display=12, show=False); plt.gcf().set_size_inches(8, 5)
plt.title(f"SHAP summary – {xai_name} (test set, Model A)"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig20_shap_beeswarm.jpg"), dpi=300); plt.close()
f, ax = plt.subplots(figsize=(6.5, 3.8)); g = grp.head(12)[::-1]; ax.barh(g.index, g.values, color="#2a5c8a")
ax.set_xlabel("Mean |SHAP value| (percentage points)"); ax.set_title("Grouped SHAP importance (one-hot levels summed)")
f.tight_layout(); f.savefig(os.path.join(FIG, "figS2_shap_grouped.jpg"), dpi=300); plt.close(f)
# Dependence: usage coloured by skill
iu, isk = sv.feature_names.index("AI agent usage"), sv.feature_names.index("AI skill level")
f, ax = plt.subplots(figsize=(6.5, 4))
raw_u = Xte["AI_Agent_Usage_ord"].values + np.random.default_rng(1).uniform(-.15, .15, len(Xte))
scat = ax.scatter(raw_u, sv.values[:, iu], c=Xte["AI_Skill_Level_ord"].values, cmap="viridis", s=14)
cb = plt.colorbar(scat, ax=ax, ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(ORD["AI_Skill_Level"]); ax.axhline(0, color="k", lw=.6)
ax.set_xticks(range(5)); ax.set_xticklabels(ORD["AI_Agent_Usage"], fontsize=8); ax.set_ylabel("SHAP value for AI agent usage (pp)")
ax.set_title("SHAP dependence of AI agent usage, coloured by AI skill"); f.tight_layout(); f.savefig(os.path.join(FIG, "fig22_shap_dependence.jpg"), dpi=300); plt.close(f)
# SHAP interaction strength usage×skill (tree models supporting interaction values)
try:
    iv = shap.TreeExplainer(mdl).shap_interaction_values(Xt_te)
    R["shap_interaction_usage_skill_mean_abs"] = float(np.abs(iv[:, fn.index("AI_Agent_Usage_ord"), fn.index("AI_Skill_Level_ord")]).mean()*2)
except Exception as e: R["shap_interaction_usage_skill_mean_abs"] = f"n/a: {type(e).__name__}"
# Two-way PDP usage × skill on the original scale
f, ax = plt.subplots(1, 2, figsize=(10, 4))
PartialDependenceDisplay.from_estimator(pipe, Xtr[num + CAT_A], ["AI_Agent_Usage_ord", "Trust_in_AI"], kind="both", ax=ax, ice_lines_kw={"alpha": .08}, subsample=150, random_state=SEED)
f.suptitle(f"Partial dependence (bold) and ICE curves – {xai_name}"); f.tight_layout(); f.savefig(os.path.join(FIG, "figS3_pdp_ice.jpg"), dpi=300); plt.close(f)
grid_u, grid_s = range(5), range(4); pdv = np.zeros((4, 5))
for s_ in grid_s:
    for u_ in grid_u:
        Z = Xtr[num + CAT_A].copy(); Z["AI_Agent_Usage_ord"] = u_; Z["AI_Skill_Level_ord"] = s_
        pdv[s_, u_] = pipe.predict(Z).mean()
R["pdp_usage_by_skill"] = {ORD["AI_Skill_Level"][s_]: dict(zip(ORD["AI_Agent_Usage"], pdv[s_].round(2))) for s_ in grid_s}
f, ax = plt.subplots(figsize=(6.5, 3.8))
for s_, col in zip(grid_s, ["#8fb3d9", "#4a7fb5", "#2a5c8a", "#1b3d5f"]): ax.plot(grid_u, pdv[s_], marker="o", color=col, label=ORD["AI_Skill_Level"][s_])
ax.set_xticks(grid_u); ax.set_xticklabels(ORD["AI_Agent_Usage"]); ax.set_ylabel("Partial dependence: predicted\nproductivity change (%)"); ax.legend(title="AI skill", fontsize=8, frameon=False)
ax.set_title(f"Two-way partial dependence: usage × AI skill ({xai_name})"); f.tight_layout(); f.savefig(os.path.join(FIG, "fig23_pdp_usage_skill.jpg"), dpi=300); plt.close(f)
# Individual explanations: one low-skill heavy user and one expert
idx_lo = int(np.argmin(np.where(Xte["AI_Skill_Level_ord"].values == 0, -Xte["AI_Agent_Usage_ord"].values, 99)))
idx_hi = int(np.argmax(np.where(Xte["AI_Skill_Level_ord"].values == 3, Xte["AI_Agent_Usage_ord"].values, -1)))
R["individual"] = {}
for tag, i in [("beginner", idx_lo), ("expert", idx_hi)]:
    shap.plots.waterfall(sv[i], max_display=9, show=False); plt.gcf().set_size_inches(7.5, 4.2)
    plt.title(f"Individual SHAP explanation – {tag} respondent (test set)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"figS4{'a' if tag == 'beginner' else 'b'}_waterfall_{tag}.jpg"), dpi=300); plt.close()
    R["individual"][tag] = dict(record=str(df.loc[Xte.index[i], "Record_ID"]), usage=ORD["AI_Agent_Usage"][int(Xte.iloc[i]["AI_Agent_Usage_ord"])],
                                skill=ORD["AI_Skill_Level"][int(Xte.iloc[i]["AI_Skill_Level_ord"])], actual=float(yte.iloc[i]),
                                predicted=float(sv.base_values[i] + sv.values[i].sum()), base=float(sv.base_values[i]))
# Linear-model permutation importance (for comparison with SHAP ranking)
lin, numl = best_reg["Linear regression"]
pi = permutation_importance(lin, Xte[numl + CAT_A], yte, n_repeats=30, random_state=SEED, scoring="r2")
R["perm_importance_linear"] = dict(sorted({c: float(v) for c, v in zip(numl + CAT_A, pi.importances_mean)}.items(), key=lambda x: -x[1])[:10])
json.dump(R, open(os.path.join(OUT, "phase6_7_results.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
pd.DataFrame({n: {**{"cv_R2": v["cv_R2"]}, **{f"test_{k}": x for k, x in v["test"].items()}, "train_R2": v["train"]["R2"]} for n, v in reg_res.items()}).T.round(4).to_csv(os.path.join(OUT, "table_ml_regression.csv"))
pd.DataFrame({n: {**{"cv_AUC": v["cv_AUC"], "train_AUC": v["train_AUC"]}, **v["test"]} for n, v in cl_res.items()}).T.round(4).to_csv(os.path.join(OUT, "table_ml_classification.csv"))
print(json.dumps({k: R[k] for k in ["selected_regression_model", "xai_model", "modelB", "leakage_checks", "repeated_cv_classification", "selected_classifier", "shap_grouped", "pdp_usage_by_skill", "individual", "shap_interaction_usage_skill_mean_abs", "perm_importance_linear"]}, indent=1, default=float))
