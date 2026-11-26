import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(RAW)
raw_cols = list(df.columns)
log = {}

log["raw_rows"], log["raw_cols"] = df.shape
print("Shape:", df.shape)
print(df.dtypes.value_counts())

dictionary = [
    ("Age", "Employee age in years", "Numerical", "Discrete"),
    ("Attrition", "Whether the employee left the company (Yes/No) - TARGET", "Categorical", "Binary"),
    ("BusinessTravel", "Frequency of business travel", "Categorical", "Ordinal"),
    ("DailyRate", "Daily rate figure", "Numerical", "Continuous"),
    ("Department", "Department the employee works in", "Categorical", "Nominal"),
    ("DistanceFromHome", "Distance from home to office", "Numerical", "Discrete"),
    ("Education", "Education level: 1 Below College, 2 College, 3 Bachelor, 4 Master, 5 Doctor", "Categorical", "Ordinal"),
    ("EducationField", "Field of study", "Categorical", "Nominal"),
    ("EmployeeCount", "Always 1 - row counter", "Numerical", "Constant"),
    ("EmployeeNumber", "Unique employee ID", "Identifier", "ID"),
    ("EnvironmentSatisfaction", "Satisfaction with work environment: 1 Low .. 4 Very High", "Categorical", "Ordinal"),
    ("Gender", "Gender of employee", "Categorical", "Binary"),
    ("HourlyRate", "Hourly rate figure", "Numerical", "Continuous"),
    ("JobInvolvement", "Involvement in job: 1 Low .. 4 Very High", "Categorical", "Ordinal"),
    ("JobLevel", "Seniority level 1 (junior) to 5 (executive)", "Categorical", "Ordinal"),
    ("JobRole", "Job title / role", "Categorical", "Nominal"),
    ("JobSatisfaction", "Satisfaction with job: 1 Low .. 4 Very High", "Categorical", "Ordinal"),
    ("MaritalStatus", "Single / Married / Divorced", "Categorical", "Nominal"),
    ("MonthlyIncome", "Monthly salary in dollars", "Numerical", "Continuous"),
    ("MonthlyRate", "Monthly rate figure", "Numerical", "Continuous"),
    ("NumCompaniesWorked", "Number of companies worked at (including current)", "Numerical", "Discrete"),
    ("Over18", "Always 'Y' - over 18 flag", "Categorical", "Constant"),
    ("OverTime", "Whether the employee works overtime (Yes/No)", "Categorical", "Binary"),
    ("PercentSalaryHike", "% salary increase at last appraisal", "Numerical", "Discrete"),
    ("PerformanceRating", "Performance rating: 1 Low, 2 Good, 3 Excellent, 4 Outstanding", "Categorical", "Ordinal"),
    ("RelationshipSatisfaction", "Satisfaction with co-worker relationships: 1 Low .. 4 Very High", "Categorical", "Ordinal"),
    ("StandardHours", "Always 80 - standard hours", "Numerical", "Constant"),
    ("StockOptionLevel", "Stock option level 0-3", "Categorical", "Ordinal"),
    ("TotalWorkingYears", "Total years of work experience", "Numerical", "Discrete"),
    ("TrainingTimesLastYear", "Number of trainings attended last year", "Numerical", "Discrete"),
    ("WorkLifeBalance", "Work-life balance: 1 Bad, 2 Good, 3 Better, 4 Best", "Categorical", "Ordinal"),
    ("YearsAtCompany", "Years at the current company (tenure)", "Numerical", "Discrete"),
    ("YearsInCurrentRole", "Years in the current role", "Numerical", "Discrete"),
    ("YearsSinceLastPromotion", "Years since last promotion", "Numerical", "Discrete"),
    ("YearsWithCurrManager", "Years with the current manager", "Numerical", "Discrete"),
]
dd = pd.DataFrame(dictionary, columns=["Column", "Description", "Data Type", "Scale"])
dd["Unique Values"] = dd["Column"].map(df.nunique())
dd["Example"] = dd["Column"].map(lambda c: df[c].iloc[0])
dd["Missing"] = dd["Column"].map(df.isna().sum())
dd.to_csv(OUT / "data_dictionary.csv", index=False)
assert set(dd.Column) == set(df.columns), "dictionary does not match columns"

checks = {}
checks["missing_values_total"] = int(df.isna().sum().sum())
checks["duplicate_rows"] = int(df.duplicated().sum())
checks["duplicate_employee_ids"] = int(df.EmployeeNumber.duplicated().sum())
checks["constant_columns"] = [c for c in df if df[c].nunique() == 1]
text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
checks["whitespace_issues"] = int(sum((df[c] != df[c].str.strip()).sum() for c in text_cols))
checks["logic"] = {
    "YearsAtCompany > TotalWorkingYears": int((df.YearsAtCompany > df.TotalWorkingYears).sum()),
    "YearsInCurrentRole > YearsAtCompany": int((df.YearsInCurrentRole > df.YearsAtCompany).sum()),
    "YearsWithCurrManager > YearsAtCompany": int((df.YearsWithCurrManager > df.YearsAtCompany).sum()),
    "YearsSinceLastPromotion > YearsAtCompany": int((df.YearsSinceLastPromotion > df.YearsAtCompany).sum()),
    "Started working before age 16 (Age - TotalWorkingYears < 16)": int(((df.Age - df.TotalWorkingYears) < 16).sum()),
    "Age < 18": int((df.Age < 18).sum()),
}
ranges = {"Education": (1, 5), "EnvironmentSatisfaction": (1, 4), "JobInvolvement": (1, 4),
          "JobLevel": (1, 5), "JobSatisfaction": (1, 4), "RelationshipSatisfaction": (1, 4),
          "WorkLifeBalance": (1, 4), "PerformanceRating": (1, 4), "StockOptionLevel": (0, 3)}
checks["out_of_range"] = {c: int((~df[c].between(*r)).sum()) for c, r in ranges.items()}
checks["id_gap"] = f"IDs run from 1 to {df.EmployeeNumber.max()} but there are only {len(df)} rows"

out_rows = []
for c in df.select_dtypes("number").columns:
    if df[c].nunique() <= 10 or c == "EmployeeNumber":
        continue
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((df[c] < lo) | (df[c] > hi)).sum())
    out_rows.append({"column": c, "lower_fence": round(float(lo), 1), "upper_fence": round(float(hi), 1),
                     "n_outliers": n, "pct": round(100 * n / len(df), 1), "max": int(df[c].max())})
checks["outliers"] = out_rows

checks["rate_vs_income_corr"] = df[["MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate"]].corr().loc["MonthlyIncome"].round(3).to_dict()
log["checks"] = checks

actions = []
drop = ["EmployeeCount", "Over18", "StandardHours"]
df = df.drop(columns=drop)
actions.append(("Dropped constant columns",
                "EmployeeCount, Over18 and StandardHours have one value for every employee, so they cannot explain attrition."))

df["AttritionFlag"] = (df.Attrition == "Yes").astype(int)
actions.append(("Created AttritionFlag", "Attrition Yes/No converted to 1/0 so the average of the column is the attrition rate."))

labels = {
    "Education": {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"},
    "EnvironmentSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobInvolvement": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "JobSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "RelationshipSatisfaction": {1: "Low", 2: "Medium", 3: "High", 4: "Very High"},
    "WorkLifeBalance": {1: "Bad", 2: "Good", 3: "Better", 4: "Best"},
    "PerformanceRating": {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"},
}
for col, mp in labels.items():
    df[col + "Label"] = df[col].map(mp)
actions.append(("Added label columns",
                "Coded 1-4 columns (Education, JobSatisfaction, WorkLifeBalance ...) got readable *Label columns for the dashboard. Numeric codes are kept for modelling."))

df["AgeGroup"] = pd.cut(df.Age, [17, 25, 35, 45, 55, 100], labels=["18-25", "26-35", "36-45", "46-55", "56+"])
df["IncomeBand"] = pd.cut(df.MonthlyIncome, [0, 3000, 5000, 8000, 12000, 1e9], labels=["<3K", "3K-5K", "5K-8K", "8K-12K", "12K+"])
df["TenureBand"] = pd.cut(df.YearsAtCompany, [-1, 1, 3, 5, 10, 100], labels=["0-1 yrs", "2-3 yrs", "4-5 yrs", "6-10 yrs", "10+ yrs"])
df["DistanceBand"] = pd.cut(df.DistanceFromHome, [0, 5, 10, 20, 100], labels=["1-5", "6-10", "11-20", "21+"])
df["PromotionGap"] = pd.cut(df.YearsSinceLastPromotion, [-1, 0, 2, 5, 100], labels=["Promoted this year", "1-2 yrs", "3-5 yrs", "6+ yrs"])
df["ExperienceBand"] = pd.cut(df.TotalWorkingYears, [-1, 2, 5, 10, 20, 100], labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "20+ yrs"])
df["IncomeVsLevelMedian"] = (df.MonthlyIncome / df.groupby("JobLevel").MonthlyIncome.transform("median")).round(2)
df["PayPosition"] = pd.cut(df.IncomeVsLevelMedian, [0, 0.85, 1.15, 100], labels=["Below peers", "At peers", "Above peers"])
df["AvgSatisfaction"] = df[["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis=1).round(2)
actions.append(("Created analysis bands",
                "AgeGroup, IncomeBand, TenureBand, DistanceBand, PromotionGap, ExperienceBand, PayPosition (salary vs the median of the same JobLevel) and AvgSatisfaction were derived."))

mi_hi = next(o["upper_fence"] for o in out_rows if o["column"] == "MonthlyIncome")
df["IncomeOutlier"] = (df.MonthlyIncome > mi_hi).astype(int)
actions.append(("Outliers retained but flagged",
                "MonthlyIncome, tenure and experience outliers are genuine senior or long-serving staff. Deleting them would remove exactly the people we want to study, so an IncomeOutlier flag was added instead."))

for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]) and c != "Attrition":
        df[c] = df[c].astype("category")
actions.append(("Data types", "Text columns converted to the category type; numeric codes kept as integers."))
actions.append(("Missing values and duplicates", "None found, so no imputation and no row removal were needed."))
actions.append(("EmployeeNumber", "Kept only as an ID. It is excluded from every model and correlation."))
actions.append(("Rate columns",
                "DailyRate, HourlyRate and MonthlyRate show almost no correlation with MonthlyIncome, so they were kept but treated as low-trust fields."))

log["actions"] = actions
log["clean_rows"], log["clean_cols"] = df.shape
log["new_columns"] = [c for c in df.columns if c not in raw_cols]
df.to_csv(BASE / "data" / "cleaned_employee_attrition.csv", index=False)
(OUT / "cleaning_log.json").write_text(json.dumps(log, indent=2, default=str))
print(json.dumps(checks, indent=2, default=str))
print(f"\nClean file saved: {df.shape[0]} rows x {df.shape[1]} columns")
