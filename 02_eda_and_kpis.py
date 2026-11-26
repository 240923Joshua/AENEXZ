import json
import textwrap
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent.parent
FIG, OUT = BASE / "figures", BASE / "output"
FIG.mkdir(exist_ok=True)
df = pd.read_csv(BASE / "data" / "cleaned_employee_attrition.csv")

orders = {
    "AgeGroup": ["18-25", "26-35", "36-45", "46-55", "56+"],
    "IncomeBand": ["<3K", "3K-5K", "5K-8K", "8K-12K", "12K+"],
    "TenureBand": ["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs", "10+ yrs"],
    "DistanceBand": ["1-5", "6-10", "11-20", "21+"],
    "PromotionGap": ["Promoted this year", "1-2 yrs", "3-5 yrs", "6+ yrs"],
    "ExperienceBand": ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "20+ yrs"],
    "PayPosition": ["Below peers", "At peers", "Above peers"],
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "JobSatisfactionLabel": ["Low", "Medium", "High", "Very High"],
    "EnvironmentSatisfactionLabel": ["Low", "Medium", "High", "Very High"],
    "RelationshipSatisfactionLabel": ["Low", "Medium", "High", "Very High"],
    "JobInvolvementLabel": ["Low", "Medium", "High", "Very High"],
    "WorkLifeBalanceLabel": ["Bad", "Good", "Better", "Best"],
    "EducationLabel": ["Below College", "College", "Bachelor", "Master", "Doctor"],
}
for c, o in orders.items():
    df[c] = pd.Categorical(df[c], categories=o, ordered=True)

STAY, LEFT, GREY = "#4C78A8", "#E4572E", "#8C8C8C"
sns.set_theme(style="whitegrid", font_scale=0.95)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
OVERALL = df.AttritionFlag.mean() * 100


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def rate_table(col):
    g = df.groupby(col, observed=True).AttritionFlag.agg(["count", "sum", "mean"])
    g.columns = ["Employees", "Leavers", "Rate"]
    g["Rate"] *= 100
    return g


def rate_bar(ax, col, title=None, horizontal=False, rotate=0, sort=False):
    g = rate_table(col)
    if sort:
        g = g.sort_values("Rate", ascending=horizontal)
    colors = [LEFT if r > OVERALL + 3 else STAY for r in g.Rate]
    if horizontal:
        ax.barh(g.index.astype(str), g.Rate, color=colors)
        ax.axvline(OVERALL, color=GREY, ls="--", lw=1)
        for i, (r, n) in enumerate(zip(g.Rate, g.Employees)):
            ax.text(r + 0.4, i, f"{r:.1f}%  (n={n})", va="center", fontsize=8)
        ax.set_xlim(0, g.Rate.max() * 1.35)
        ax.set_xlabel("Attrition rate (%)")
    else:
        ax.bar([textwrap.fill(str(i), 13) for i in g.index], g.Rate, color=colors)
        ax.axhline(OVERALL, color=GREY, ls="--", lw=1)
        for i, (r, n) in enumerate(zip(g.Rate, g.Employees)):
            ax.text(i, r + 0.5, f"{r:.1f}%\nn={n}", ha="center", fontsize=8)
        ax.set_ylim(0, g.Rate.max() * 1.3)
        ax.set_ylabel("Attrition rate (%)")
        ax.tick_params(axis="x", rotation=rotate)
    ax.set_title(title or col, fontsize=10, fontweight="bold")
    ax.set_xlabel(ax.get_xlabel() if horizontal else "")
    ax.set_ylabel(ax.get_ylabel() if not horizontal else "")


left, stay = df[df.AttritionFlag == 1], df[df.AttritionFlag == 0]
k = {
    "headcount": len(df),
    "leavers": int(len(left)),
    "stayers": int(len(stay)),
    "attrition_rate": round(OVERALL, 1),
    "retention_rate": round(100 - OVERALL, 1),
    "avg_age": round(df.Age.mean(), 1),
    "avg_age_left": round(left.Age.mean(), 1), "avg_age_stay": round(stay.Age.mean(), 1),
    "avg_income": round(df.MonthlyIncome.mean()),
    "avg_income_left": round(left.MonthlyIncome.mean()), "avg_income_stay": round(stay.MonthlyIncome.mean()),
    "median_income_left": round(left.MonthlyIncome.median()), "median_income_stay": round(stay.MonthlyIncome.median()),
    "avg_tenure": round(df.YearsAtCompany.mean(), 1),
    "avg_tenure_left": round(left.YearsAtCompany.mean(), 1), "avg_tenure_stay": round(stay.YearsAtCompany.mean(), 1),
    "median_tenure_left": float(left.YearsAtCompany.median()), "median_tenure_stay": float(stay.YearsAtCompany.median()),
    "early_attrition_share_of_leavers": round((left.YearsAtCompany <= 2).mean() * 100, 1),
    "first_year_attrition_rate": round(df[df.YearsAtCompany <= 1].AttritionFlag.mean() * 100, 1),
    "overtime_share": round((df.OverTime == "Yes").mean() * 100, 1),
    "overtime_attrition": round(df[df.OverTime == "Yes"].AttritionFlag.mean() * 100, 1),
    "no_overtime_attrition": round(df[df.OverTime == "No"].AttritionFlag.mean() * 100, 1),
    "overtime_share_of_leavers": round((left.OverTime == "Yes").mean() * 100, 1),
    "avg_job_satisfaction": round(df.JobSatisfaction.mean(), 2),
    "avg_job_sat_left": round(left.JobSatisfaction.mean(), 2), "avg_job_sat_stay": round(stay.JobSatisfaction.mean(), 2),
    "avg_wlb": round(df.WorkLifeBalance.mean(), 2),
    "avg_wlb_left": round(left.WorkLifeBalance.mean(), 2), "avg_wlb_stay": round(stay.WorkLifeBalance.mean(), 2),
    "avg_env_left": round(left.EnvironmentSatisfaction.mean(), 2), "avg_env_stay": round(stay.EnvironmentSatisfaction.mean(), 2),
    "avg_years_since_promo": round(df.YearsSinceLastPromotion.mean(), 1),
    "avg_salary_hike": round(df.PercentSalaryHike.mean(), 1),
    "avg_hike_left": round(left.PercentSalaryHike.mean(), 1), "avg_hike_stay": round(stay.PercentSalaryHike.mean(), 1),
    "avg_distance_left": round(left.DistanceFromHome.mean(), 1), "avg_distance_stay": round(stay.DistanceFromHome.mean(), 1),
    "avg_companies_worked": round(df.NumCompaniesWorked.mean(), 1),
    "avg_stock_left": round(left.StockOptionLevel.mean(), 2), "avg_stock_stay": round(stay.StockOptionLevel.mean(), 2),
    "high_performer_attrition": round(df[df.PerformanceRating == 4].AttritionFlag.mean() * 100, 1),
    "low_perf_attrition": round(df[df.PerformanceRating == 3].AttritionFlag.mean() * 100, 1),
}
def slice_rate(mask):
    return {"n": int(mask.sum()), "leavers": int(df[mask].AttritionFlag.sum()),
            "rate": round(df[mask].AttritionFlag.mean() * 100, 1)}

k["slices"] = {
    "overtime_single": slice_rate((df.OverTime == "Yes") & (df.MaritalStatus == "Single")),
    "overtime_level1": slice_rate((df.OverTime == "Yes") & (df.JobLevel == 1)),
    "overtime_lowsat": slice_rate((df.OverTime == "Yes") & (df.JobSatisfaction <= 2)),
    "no_ot_married_level3plus": slice_rate((df.OverTime == "No") & (df.MaritalStatus != "Single") & (df.JobLevel >= 3)),
    "sales_rep": slice_rate(df.JobRole == "Sales Representative"),
    "young_lowpay": slice_rate((df.Age <= 30) & (df.MonthlyIncome < 3500)),
    "new_hire_ot": slice_rate((df.YearsAtCompany <= 2) & (df.OverTime == "Yes")),
    "freq_travel_ot": slice_rate((df.BusinessTravel == "Travel_Frequently") & (df.OverTime == "Yes")),
    "stock0_single": slice_rate((df.StockOptionLevel == 0) & (df.MaritalStatus == "Single")),
    "stock1plus": slice_rate(df.StockOptionLevel >= 1),
    "stock0": slice_rate(df.StockOptionLevel == 0),
    "lowwlb_ot": slice_rate((df.WorkLifeBalance == 1) & (df.OverTime == "Yes")),
    "all_good_noot": slice_rate((df.OverTime == "No") & (df.JobSatisfaction >= 3) & (df.WorkLifeBalance >= 3)),
}
(OUT / "kpis.json").write_text(json.dumps(k, indent=2))
print(json.dumps(k, indent=2))

seg_cols = ["Department", "JobRole", "OverTime", "BusinessTravel", "MaritalStatus", "Gender", "EducationField",
            "EducationLabel", "AgeGroup", "IncomeBand", "TenureBand", "DistanceBand", "PromotionGap",
            "ExperienceBand", "PayPosition", "JobLevel", "StockOptionLevel", "NumCompaniesWorked",
            "JobSatisfactionLabel", "EnvironmentSatisfactionLabel", "RelationshipSatisfactionLabel",
            "JobInvolvementLabel", "WorkLifeBalanceLabel", "PerformanceRating", "TrainingTimesLastYear"]
rows = []
for c in seg_cols:
    t = rate_table(c).reset_index()
    t.insert(0, "Variable", c)
    t = t.rename(columns={c: "Segment"})
    t["Segment"] = t["Segment"].astype(str)
    t["Lift"] = (t.Rate / OVERALL).round(2)
    rows.append(t)
seg = pd.concat(rows)
seg["Rate"] = seg.Rate.round(1)
seg.to_csv(OUT / "segment_attrition_rates.csv", index=False)

num_cols = ["Age", "DistanceFromHome", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike",
            "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsInCurrentRole",
            "YearsSinceLastPromotion", "YearsWithCurrManager", "DailyRate", "HourlyRate", "MonthlyRate"]
ns = df[num_cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
ns["skew"] = df[num_cols].skew()
ns.round(2).to_csv(OUT / "numeric_summary.csv")
cat_cols = ["Attrition", "BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime"]
cs = []
for c in cat_cols:
    vc = df[c].value_counts()
    cs.append({"Column": c, "Categories": len(vc), "Most common": vc.index[0], "Share %": round(vc.iloc[0] / len(df) * 100, 1)})
pd.DataFrame(cs).to_csv(OUT / "categorical_summary.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].pie([k["stayers"], k["leavers"]], labels=[f"Stayed\n{k['stayers']}", f"Left\n{k['leavers']}"],
          colors=[STAY, LEFT], autopct="%1.1f%%", startangle=90, wedgeprops=dict(width=0.45, edgecolor="white"))
ax[0].set_title("Overall attrition", fontweight="bold")
dept = rate_table("Department")
dl = [textwrap.fill(i, 13) for i in dept.index]
ax[1].bar(dl, dept.Leavers, color=LEFT, label="Left")
ax[1].bar(dl, dept.Employees - dept.Leavers, bottom=dept.Leavers, color=STAY, label="Stayed")
for i, (r, n) in enumerate(zip(dept.Rate, dept.Employees)):
    ax[1].text(i, n + 15, f"{r:.1f}% left", ha="center", fontsize=9)
ax[1].set_title("Headcount by department", fontweight="bold"); ax[1].legend(); ax[1].set_ylim(0, dept.Employees.max() * 1.15)
save(fig, "fig01_attrition_overview.png")

cols = ["Age", "MonthlyIncome", "DistanceFromHome", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion",
        "NumCompaniesWorked", "PercentSalaryHike", "TrainingTimesLastYear"]
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for a, c in zip(axes.ravel(), cols):
    sns.histplot(df[c], bins=25 if df[c].nunique() > 12 else df[c].nunique(), color=STAY, ax=a, kde=df[c].nunique() > 12)
    a.set_title(f"{c}  (skew {df[c].skew():.2f})", fontsize=10, fontweight="bold"); a.set_xlabel("")
save(fig, "fig02_numeric_distributions.png")

cols = ["BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus", "OverTime", "JobLevel"]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for a, c in zip(axes.ravel(), cols):
    vc = df[c].value_counts()
    if len(vc) > 5:
        a.barh(vc.index.astype(str), vc.values, color=STAY); a.invert_yaxis()
    else:
        a.bar(vc.index.astype(str), vc.values, color=STAY); a.tick_params(axis="x", rotation=15)
    a.set_title(c, fontsize=10, fontweight="bold")
    a.tick_params(labelsize=8)
save(fig, "fig03_categorical_counts.png")

cols = ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "YearsInCurrentRole",
        "YearsWithCurrManager", "YearsSinceLastPromotion"]
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for a, c in zip(axes.ravel(), cols):
    sns.boxplot(data=df, x="Attrition", y=c, order=["No", "Yes"], palette=[STAY, LEFT], ax=a, fliersize=2)
    a.set_title(c, fontsize=10, fontweight="bold"); a.set_xlabel("")
save(fig, "fig04_boxplots_by_attrition.png")

cc = ["AttritionFlag", "Age", "MonthlyIncome", "JobLevel", "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
      "YearsSinceLastPromotion", "YearsWithCurrManager", "DistanceFromHome", "NumCompaniesWorked", "PercentSalaryHike",
      "StockOptionLevel", "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobInvolvement",
      "RelationshipSatisfaction", "PerformanceRating", "TrainingTimesLastYear", "Education"]
corr = df[cc].corr()
fig, ax = plt.subplots(figsize=(12, 10))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
            linewidths=.4, cbar_kws={"shrink": .7}, ax=ax)
ax.set_title("Correlation matrix", fontweight="bold")
save(fig, "fig05_correlation_heatmap.png")
corr["AttritionFlag"].drop("AttritionFlag").sort_values().round(3).to_csv(OUT / "corr_with_attrition.csv", header=["corr"])
s = corr["AttritionFlag"].drop("AttritionFlag").sort_values()
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(s.index, s.values, color=[LEFT if v > 0 else STAY for v in s.values])
ax.axvline(0, color="black", lw=.8)
for i, v in enumerate(s.values):
    ax.text(v + (0.004 if v > 0 else -0.004), i, f"{v:.2f}", va="center", ha="left" if v > 0 else "right", fontsize=8)
ax.set_title("Correlation of each numeric field with attrition", fontweight="bold")
save(fig, "fig06_correlation_with_attrition.png")

fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.6]})
rate_bar(ax[0], "Department", "Attrition by department")
rate_bar(ax[1], "JobRole", "Attrition by job role", horizontal=True, sort=True)
save(fig, "fig07_department_jobrole.png")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
rate_bar(ax[0], "OverTime", "Attrition by overtime")
ot = df.groupby(["JobLevel", "OverTime"]).AttritionFlag.mean().unstack() * 100
ot.plot(kind="bar", ax=ax[1], color=[STAY, LEFT]); ax[1].set_title("Overtime x job level", fontweight="bold", fontsize=10)
ax[1].set_ylabel("Attrition rate (%)"); ax[1].tick_params(axis="x", rotation=0); ax[1].axhline(OVERALL, color=GREY, ls="--", lw=1)
ot2 = df.groupby(["MaritalStatus", "OverTime"]).AttritionFlag.mean().unstack() * 100
ot2.plot(kind="bar", ax=ax[2], color=[STAY, LEFT]); ax[2].set_title("Overtime x marital status", fontweight="bold", fontsize=10)
ax[2].set_ylabel(""); ax[2].tick_params(axis="x", rotation=0); ax[2].axhline(OVERALL, color=GREY, ls="--", lw=1)
save(fig, "fig08_overtime.png")

fig, ax = plt.subplots(2, 2, figsize=(13, 9))
rate_bar(ax[0, 0], "IncomeBand", "Attrition by monthly income band")
rate_bar(ax[0, 1], "PayPosition", "Attrition by pay vs peers at same job level")
sns.kdeplot(data=df, x="MonthlyIncome", hue="Attrition", palette={"No": STAY, "Yes": LEFT}, fill=True, common_norm=False, ax=ax[1, 0])
ax[1, 0].set_title("Income distribution: stayed vs left", fontweight="bold", fontsize=10)
rate_bar(ax[1, 1], "JobLevel", "Attrition by job level")
save(fig, "fig09_salary_pay.png")

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for a, c, t in zip(ax.ravel(), ["JobSatisfactionLabel", "EnvironmentSatisfactionLabel", "WorkLifeBalanceLabel",
                                 "RelationshipSatisfactionLabel", "JobInvolvementLabel", "PerformanceRating"],
                    ["Job satisfaction", "Environment satisfaction", "Work-life balance", "Relationship satisfaction",
                     "Job involvement", "Performance rating (3=Excellent, 4=Outstanding)"]):
    rate_bar(a, c, t)
save(fig, "fig10_satisfaction_wlb.png")

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
rate_bar(ax[0, 0], "AgeGroup", "Attrition by age group")
rate_bar(ax[0, 1], "Gender", "Attrition by gender")
rate_bar(ax[0, 2], "MaritalStatus", "Attrition by marital status")
rate_bar(ax[1, 0], "EducationLabel", "Attrition by education level", rotate=20)
rate_bar(ax[1, 1], "EducationField", "Attrition by education field", rotate=25)
rate_bar(ax[1, 2], "NumCompaniesWorked", "Attrition by # of companies worked")
save(fig, "fig11_demographics.png")

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
rate_bar(ax[0, 0], "TenureBand", "Attrition by tenure at company")
rate_bar(ax[0, 1], "ExperienceBand", "Attrition by total experience")
rate_bar(ax[0, 2], "PromotionGap", "Attrition by years since last promotion")
yrs = df.groupby("YearsAtCompany").AttritionFlag.mean().mul(100).loc[:20]
ax[1, 0].plot(yrs.index, yrs.values, marker="o", color=LEFT); ax[1, 0].axhline(OVERALL, color=GREY, ls="--", lw=1)
ax[1, 0].set_title("Attrition rate by exact tenure (years)", fontweight="bold", fontsize=10); ax[1, 0].set_ylabel("Attrition rate (%)")
rate_bar(ax[1, 1], "TrainingTimesLastYear", "Attrition by training sessions last year")
sns.kdeplot(data=df, x="YearsAtCompany", hue="Attrition", palette={"No": STAY, "Yes": LEFT}, fill=True, common_norm=False, ax=ax[1, 2], clip=(0, 40))
ax[1, 2].set_title("Tenure distribution: stayed vs left", fontweight="bold", fontsize=10)
save(fig, "fig12_tenure_career.png")

fig, ax = plt.subplots(1, 4, figsize=(17, 4.5))
rate_bar(ax[0], "BusinessTravel", "Business travel", rotate=15)
rate_bar(ax[1], "DistanceBand", "Distance from home")
rate_bar(ax[2], "StockOptionLevel", "Stock option level")
sh = df.groupby(pd.cut(df.PercentSalaryHike, [10, 12, 14, 17, 20, 25])).AttritionFlag.agg(["mean", "count"])
ax[3].bar(sh.index.astype(str), sh["mean"] * 100, color=STAY); ax[3].axhline(OVERALL, color=GREY, ls="--", lw=1)
ax[3].set_title("Last % salary hike", fontweight="bold", fontsize=10); ax[3].tick_params(axis="x", rotation=15)
for i, v in enumerate(sh["mean"] * 100):
    ax[3].text(i, v + .4, f"{v:.1f}%", ha="center", fontsize=8)
save(fig, "fig13_travel_distance_stock.png")

fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
h1 = df.pivot_table(index="JobRole", columns="OverTime", values="AttritionFlag", aggfunc="mean") * 100
sns.heatmap(h1, annot=True, fmt=".1f", cmap="OrRd", ax=ax[0], cbar_kws={"label": "Attrition %"}, vmin=0, vmax=60)
ax[0].set_title("Attrition % : Job role x Overtime", fontweight="bold"); ax[0].set_ylabel("")
h2 = df.pivot_table(index="JobSatisfactionLabel", columns="WorkLifeBalanceLabel", values="AttritionFlag", aggfunc="mean", observed=True) * 100
sns.heatmap(h2, annot=True, fmt=".1f", cmap="OrRd", ax=ax[1], cbar_kws={"label": "Attrition %"}, vmin=0, vmax=60)
ax[1].set_title("Attrition % : Job satisfaction x Work-life balance", fontweight="bold"); ax[1].set_ylabel("Job satisfaction"); ax[1].set_xlabel("Work-life balance")
save(fig, "fig14_heatmaps_interactions.png")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=df, x="Age", y="MonthlyIncome", hue="Attrition", palette={"No": STAY, "Yes": LEFT}, alpha=.6, s=22, ax=ax[0])
ax[0].set_title("Age vs monthly income", fontweight="bold")
sns.boxplot(data=df, x="JobLevel", y="MonthlyIncome", hue="Attrition", palette={"No": STAY, "Yes": LEFT}, ax=ax[1], fliersize=2)
ax[1].set_title("Monthly income by job level", fontweight="bold")
save(fig, "fig15_income_age_level.png")

print("\nFigures:", sorted(p.name for p in FIG.glob("*.png")))
