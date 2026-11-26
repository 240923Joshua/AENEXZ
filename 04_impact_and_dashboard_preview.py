import json
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
FIG, OUT = BASE / "figures", BASE / "output"
df = pd.read_csv(BASE / "data" / "cleaned_employee_attrition.csv")
STAY, LEFT, GREY, NAVY = "#4C78A8", "#E4572E", "#8C8C8C", "#1F2A44"
overall = df.AttritionFlag.mean() * 100
n_left = int(df.AttritionFlag.sum())

def excess(mask, label):
    grp, rest = df[mask], df[~mask]
    r_grp, r_rest = grp.AttritionFlag.mean() * 100, rest.AttritionFlag.mean() * 100
    avoidable = len(grp) * (r_grp - r_rest) / 100
    return {"segment": label, "employees": int(len(grp)), "rate": round(r_grp, 1), "rate_rest": round(r_rest, 1),
            "excess_leavers": round(avoidable), "pct_of_all_leavers": round(avoidable / n_left * 100, 1),
            "overall_rate_if_closed": round((n_left - avoidable) / len(df) * 100, 1)}

impact = [
    excess(df.OverTime == "Yes", "Employees working overtime"),
    excess(df.StockOptionLevel == 0, "Employees with no stock options"),
    excess(df.YearsAtCompany <= 1, "Employees in first 2 years (tenure 0-1)"),
    excess(df.JobRole == "Sales Representative", "Sales Representatives"),
    excess(df.BusinessTravel == "Travel_Frequently", "Frequent business travellers"),
    excess((df.MaritalStatus == "Single"), "Single employees"),
    excess(df.JobLevel == 1, "Job level 1 employees"),
]
cost_assumption = 0.5
annual_cost = float((df[df.AttritionFlag == 1].MonthlyIncome * 12 * cost_assumption).sum())
res = {"impact": impact, "replacement_cost_pct_of_salary": cost_assumption,
       "annual_replacement_cost_of_leavers": round(annual_cost),
       "avg_replacement_cost_per_leaver": round(annual_cost / n_left)}
(OUT / "impact.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

def rate(col, order=None):
    g = df.groupby(col, observed=True).AttritionFlag.agg(["mean", "count"])
    g["mean"] *= 100
    return g.reindex(order) if order else g

fig = plt.figure(figsize=(16, 10.5), facecolor="#F4F6FA")
gs = fig.add_gridspec(4, 6, height_ratios=[0.5, 0.75, 2.3, 2.3], hspace=0.55, wspace=0.45,
                      left=0.03, right=0.97, top=0.97, bottom=0.05)
t = fig.add_subplot(gs[0, :]); t.axis("off")
t.add_patch(plt.Rectangle((0, 0), 1, 1, color=NAVY, transform=t.transAxes))
t.text(0.015, 0.5, "EMPLOYEE ATTRITION DASHBOARD", color="white", fontsize=19, fontweight="bold", va="center")
t.text(0.985, 0.5, "Filters: Department | Job Role | Gender | Age Group | OverTime", color="#C9D3EA", fontsize=10, ha="right", va="center")

cards = [("Headcount", f"{len(df):,}"), ("Leavers", f"{n_left}"), ("Attrition rate", f"{overall:.1f}%"),
         ("Avg tenure (leavers)", f"{df[df.AttritionFlag==1].YearsAtCompany.mean():.1f} yrs"),
         ("Attrition: overtime", f"{df[df.OverTime=='Yes'].AttritionFlag.mean()*100:.1f}%"),
         ("Attrition: no overtime", f"{df[df.OverTime=='No'].AttritionFlag.mean()*100:.1f}%")]
for i, (lab, val) in enumerate(cards):
    a = fig.add_subplot(gs[1, i]); a.axis("off")
    a.add_patch(plt.Rectangle((0, 0), 1, 1, color="white", ec="#DDE2EC", transform=a.transAxes))
    a.text(0.5, 0.62, val, ha="center", va="center", fontsize=22, fontweight="bold", color=LEFT if "Attrition" in lab or lab == "Leavers" else NAVY)
    a.text(0.5, 0.18, lab, ha="center", va="center", fontsize=10, color=GREY)

def bars(ax, g, title, horizontal=False, wrap=12):
    cols = [LEFT if v > overall + 3 else STAY for v in g["mean"]]
    labs = [textwrap.fill(str(i), wrap) for i in g.index]
    if horizontal:
        ax.barh(labs, g["mean"], color=cols); ax.invert_yaxis(); ax.axvline(overall, color=GREY, ls="--", lw=1)
        for i, v in enumerate(g["mean"]): ax.text(v + .5, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.set_xlim(0, g["mean"].max() * 1.25)
    else:
        ax.bar(labs, g["mean"], color=cols); ax.axhline(overall, color=GREY, ls="--", lw=1)
        for i, v in enumerate(g["mean"]): ax.text(i, v + .6, f"{v:.1f}%", ha="center", fontsize=8)
        ax.set_ylim(0, g["mean"].max() * 1.25)
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", color=NAVY)
    ax.tick_params(labelsize=8); ax.set_facecolor("white")
    for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = fig.add_subplot(gs[2, 0:2]); bars(ax, rate("Department"), "Attrition rate by department")
ax = fig.add_subplot(gs[2, 2:4]); bars(ax, rate("JobRole").sort_values("mean", ascending=False), "Attrition rate by job role", horizontal=True, wrap=22)
ax = fig.add_subplot(gs[2, 4:6])
o = df.groupby(["JobLevel", "OverTime"]).AttritionFlag.mean().unstack() * 100
o.plot(kind="bar", ax=ax, color=[STAY, LEFT], width=.75); ax.set_title("Overtime x job level", fontsize=10, fontweight="bold", loc="left", color=NAVY)
ax.axhline(overall, color=GREY, ls="--", lw=1); ax.tick_params(axis="x", rotation=0, labelsize=8); ax.set_xlabel(""); ax.legend(title="OverTime", fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax = fig.add_subplot(gs[3, 0:2]); bars(ax, rate("IncomeBand", ["<3K", "3K-5K", "5K-8K", "8K-12K", "12K+"]), "Attrition by monthly income band")
ax = fig.add_subplot(gs[3, 2:4]); bars(ax, rate("TenureBand", ["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs", "10+ yrs"]), "Attrition by tenure")
ax = fig.add_subplot(gs[3, 4:6])
h = df.pivot_table(index="JobSatisfaction", columns="WorkLifeBalance", values="AttritionFlag", aggfunc="mean") * 100
im = ax.imshow(h.values, cmap="OrRd", vmin=0, vmax=50, aspect="auto")
ax.set_xticks(range(4)); ax.set_xticklabels(["Bad", "Good", "Better", "Best"], fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(["Low", "Medium", "High", "Very High"], fontsize=8)
for i in range(4):
    for j in range(4): ax.text(j, i, f"{h.values[i, j]:.0f}%", ha="center", va="center", fontsize=9)
ax.set_title("Job satisfaction x work-life balance", fontsize=10, fontweight="bold", loc="left", color=NAVY)
ax.set_xlabel("Work-life balance", fontsize=8); ax.set_ylabel("Job satisfaction", fontsize=8)
fig.text(0.5, 0.012, "REFERENCE LAYOUT for the Tableau / Power BI build  |  orange = more than 3 points above the company average (dashed line)",
         ha="center", fontsize=9, color=GREY)
fig.savefig(FIG / "fig20_dashboard_reference.png", dpi=120, facecolor=fig.get_facecolor())
print("saved preview")
