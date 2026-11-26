import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, precision_score, confusion_matrix, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent.parent
FIG, OUT = BASE / "figures", BASE / "output"
df = pd.read_csv(BASE / "data" / "cleaned_employee_attrition.csv")
STAY, LEFT = "#4C78A8", "#E4572E"
sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

cat = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime",
       "JobLevel", "StockOptionLevel", "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
       "JobInvolvement", "RelationshipSatisfaction", "PerformanceRating", "Education"]
num = ["Age", "MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "DistanceFromHome", "NumCompaniesWorked",
       "PercentSalaryHike", "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
       "YearsSinceLastPromotion", "YearsWithCurrManager"]
rows = []
for c in cat:
    ct = pd.crosstab(df[c], df.AttritionFlag)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (len(df) * (min(ct.shape) - 1)))
    rows.append({"Variable": c, "Type": "Categorical", "Test": "Chi-square", "Statistic": round(chi2, 2),
                 "p_value": p, "Effect size": round(v, 3), "Effect measure": "Cramer's V"})
for c in num:
    a, b = df.loc[df.AttritionFlag == 1, c], df.loc[df.AttritionFlag == 0, c]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rb = 1 - 2 * u / (len(a) * len(b))
    rows.append({"Variable": c, "Type": "Numerical", "Test": "Mann-Whitney U", "Statistic": round(u, 0),
                 "p_value": p, "Effect size": round(abs(rb), 3), "Effect measure": "Rank-biserial |r|"})
tests = pd.DataFrame(rows)
tests["Significant (p<0.05)"] = np.where(tests.p_value < 0.05, "Yes", "No")
tests = tests.sort_values("Effect size", ascending=False)
tests["p_value"] = tests.p_value.map(lambda x: f"{x:.2e}")
tests.to_csv(OUT / "stat_tests.csv", index=False)
print(tests.to_string(index=False))

top = tests.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.barh(top.Variable, top["Effect size"], color=[LEFT if t == "Categorical" else STAY for t in top.Type])
for i, (v, s) in enumerate(zip(top["Effect size"], top["Significant (p<0.05)"])):
    ax.text(v + .003, i, f"{v:.2f}" + ("" if s == "Yes" else "  (n.s.)"), va="center", fontsize=8)
ax.set_title("Strength of association with attrition (top 15)\norange = categorical (Cramer's V), blue = numeric (rank-biserial)", fontweight="bold", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig16_stat_effect_sizes.png", dpi=130); plt.close(fig)

y = df.AttritionFlag
feat_num = ["Age", "DistanceFromHome", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike", "TotalWorkingYears",
            "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
            "YearsWithCurrManager", "Education", "EnvironmentSatisfaction", "JobInvolvement", "JobLevel",
            "JobSatisfaction", "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "WorkLifeBalance"]
feat_cat = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]
X = df[feat_num + feat_cat]
prep = ColumnTransformer([("num", StandardScaler(), feat_num),
                          ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), feat_cat)])
logit = Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5))])
rf = Pipeline([("prep", prep), ("m", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_depth=8,
                                                              class_weight="balanced_subsample", random_state=42, n_jobs=-1))])
skf = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}
oof = {}
for name, mdl in [("Logistic Regression", logit), ("Random Forest", rf)]:
    p = cross_val_predict(mdl, X, y, cv=skf, method="predict_proba")[:, 1]
    oof[name] = p
    pred = (p >= 0.5).astype(int)
    res[name] = {"cv_auc": round(roc_auc_score(y, p), 3), "recall": round(recall_score(y, pred), 3),
                 "precision": round(precision_score(y, pred), 3),
                 "tn_fp_fn_tp": confusion_matrix(y, pred).ravel().tolist()}
res["baseline_accuracy_predict_all_stay"] = round(1 - y.mean(), 3)
print(json.dumps(res, indent=2))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=7)
logit.fit(Xtr, ytr)
res["holdout_auc_logistic"] = round(roc_auc_score(yte, logit.predict_proba(Xte)[:, 1]), 3)

logit.fit(X, y)
names = logit.named_steps["prep"].get_feature_names_out()
coef = logit.named_steps["m"].coef_[0]
orr = pd.DataFrame({"Feature": [n.split("__")[1] for n in names], "Coefficient": coef, "OddsRatio": np.exp(coef)})
orr = orr.sort_values("OddsRatio", ascending=False).round(3)
orr.to_csv(OUT / "odds_ratios.csv", index=False)
sel = pd.concat([orr.head(10), orr.tail(10)]).drop_duplicates()
sel = sel.sort_values("OddsRatio")
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(sel.Feature, sel.OddsRatio - 1, left=1, color=[LEFT if v > 1 else STAY for v in sel.OddsRatio])
ax.axvline(1, color="black", lw=.8)
for i, v in enumerate(sel.OddsRatio):
    ax.text(v + (.03 if v > 1 else -.03), i, f"{v:.2f}", va="center", ha="left" if v > 1 else "right", fontsize=8)
ax.set_title("Logistic regression odds ratios (top 10 risk-raising / risk-lowering)\n>1 raises attrition odds, <1 lowers them", fontweight="bold", fontsize=10)
ax.set_xlabel("Odds ratio"); ax.set_xlim(0.4, sel.OddsRatio.max() * 1.12)
fig.tight_layout(); fig.savefig(FIG / "fig17_odds_ratios.png", dpi=130); plt.close(fig)

rf.fit(Xtr, ytr)
res["holdout_auc_rf"] = round(roc_auc_score(yte, rf.predict_proba(Xte)[:, 1]), 3)
pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=30, random_state=42, n_jobs=-1)
imp = pd.DataFrame({"Feature": X.columns, "Importance": pi.importances_mean, "Std": pi.importances_std}).sort_values("Importance", ascending=False)
imp.round(4).to_csv(OUT / "permutation_importance.csv", index=False)
t = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 6))
ax.barh(t.Feature, t.Importance, xerr=t.Std, color=STAY, ecolor="#999")
ax.set_title("Random forest permutation importance (drop in hold-out AUC)", fontweight="bold", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig18_permutation_importance.png", dpi=130); plt.close(fig)

p = oof["Logistic Regression"]
d = pd.DataFrame({"p": p, "y": y}).sort_values("p", ascending=False).reset_index(drop=True)
d["decile"] = (np.arange(len(d)) * 10 // len(d)) + 1
lift = d.groupby("decile").agg(Employees=("y", "size"), Leavers=("y", "sum"), AvgRisk=("p", "mean"))
lift["Rate %"] = (lift.Leavers / lift.Employees * 100).round(1)
lift["Cum capture %"] = (lift.Leavers.cumsum() / lift.Leavers.sum() * 100).round(1)
lift.round(3).to_csv(OUT / "risk_deciles.csv")
res["top20pct_capture"] = float(lift.loc[2, "Cum capture %"])
res["top30pct_capture"] = float(lift.loc[3, "Cum capture %"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, c in [("Logistic Regression", LEFT), ("Random Forest", STAY)]:
    fpr, tpr, _ = roc_curve(y, oof[name]); ax[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {res[name]['cv_auc']})")
ax[0].plot([0, 1], [0, 1], "--", color="grey"); ax[0].legend(); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("ROC curve (5-fold cross-validated)", fontweight="bold")
ax[1].bar(lift.index, lift["Rate %"], color=LEFT); ax[1].axhline(y.mean() * 100, color="grey", ls="--")
for i, (r, cc) in enumerate(zip(lift["Rate %"], lift["Cum capture %"])):
    ax[1].text(i + 1, r + 1, f"{r:.0f}%", ha="center", fontsize=8)
ax[1].set_xticks(lift.index); ax[1].set_xlabel("Risk decile (1 = highest predicted risk)"); ax[1].set_ylabel("Actual attrition rate (%)")
ax[1].set_title("Attrition rate by predicted-risk decile", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "fig19_model_performance.png", dpi=130); plt.close(fig)

cur = df.assign(RiskScore=(oof["Logistic Regression"] * 100).round(1))
cur = cur[cur.AttritionFlag == 0].sort_values("RiskScore", ascending=False)
cur["RiskBand"] = pd.cut(cur.RiskScore, [-1, 30, 60, 101], labels=["Low", "Medium", "High"])
cols = ["EmployeeNumber", "RiskScore", "RiskBand", "Department", "JobRole", "JobLevel", "Age", "MonthlyIncome",
        "OverTime", "YearsAtCompany", "JobSatisfaction", "WorkLifeBalance", "StockOptionLevel", "MaritalStatus"]
cur[cols].to_csv(OUT / "at_risk_current_employees.csv", index=False)
res["current_high_risk"] = int((cur.RiskBand == "High").sum())
res["current_medium_risk"] = int((cur.RiskBand == "Medium").sum())
res["high_risk_overtime_share"] = round((cur[cur.RiskBand == "High"].OverTime == "Yes").mean() * 100, 1)
(OUT / "model_results.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
print(lift.round(2))
print("\nTop odds ratios:\n", orr.head(8).to_string(index=False), "\n", orr.tail(8).to_string(index=False))
print("\nPermutation importance:\n", imp.head(10).round(4).to_string(index=False))
