import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Locate folders
base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "data"
charts_dir = base_dir / "charts"
charts_dir.mkdir(exist_ok=True)

# Load datasets
games = pd.read_csv(data_dir / "football_with_financials.csv")
performance = pd.read_csv(data_dir / "team_season_performance.csv")
financials = pd.read_csv(data_dir / "matched_team_financials.csv")
recruiting = pd.read_csv(data_dir / "recruiting_2021_2024.csv")
results = pd.read_csv(data_dir / "final_model_results.csv")
financial_impact = pd.read_csv(data_dir / "final_financial_impact.csv")
coefficients = pd.read_csv(data_dir / "final_logistic_coefficients.csv")
model_data = pd.read_csv(data_dir / "final_model_data.csv")

# Chart styling
sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "figure.figsize": (11, 6),
    "figure.dpi": 120,
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})

navy = "#183153"
blue = "#3978B5"
light_blue = "#8DB8DE"
gray = "#A0A7B0"
red = "#C44E52"

# Function to save charts
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        charts_dir / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close()
    print(f"Saved: {filename}")


# ==================================================
# CHART 1: Football spending vs. winning
# ==================================================

team_data = performance.merge(
    financials,
    on=["season", "team"],
    how="inner",
    validate="one_to_one"
)

team_data = team_data[
    team_data["football_expenses"] > 0
].copy()

team_data["expenses_millions"] = (
    team_data["football_expenses"] / 1_000_000
)

team_data["win_percentage"] = team_data["win_pct"] * 100

plt.figure()

sns.scatterplot(
    data=team_data,
    x="expenses_millions",
    y="win_percentage",
    hue="season",
    palette="Blues",
    alpha=0.7,
    s=55
)

plt.title("Football Spending vs. Team Success")
plt.xlabel("Prior Reporting-Year Football Expenses ($ Millions)")
plt.ylabel("FBS Win Percentage (%)")
plt.ylim(-3, 103)
plt.legend(title="Season")

save_chart("01_spending_vs_winning.png")


# ==================================================
# CHART 2: Recruiting strength vs. winning
# ==================================================

recruiting = recruiting.rename(columns={"year": "season"})

recruiting_data = performance.merge(
    recruiting,
    on=["season", "team"],
    how="inner",
    validate="one_to_one"
)

recruiting_data["win_percentage"] = (
    recruiting_data["win_pct"] * 100
)

plt.figure()

sns.regplot(
    data=recruiting_data,
    x="points",
    y="win_percentage",
    scatter_kws={
        "alpha": 0.45,
        "color": blue,
        "s": 40
    },
    line_kws={
        "color": navy,
        "linewidth": 3
    },
    ci=None
)

plt.title("Recruiting Strength vs. Team Success")
plt.xlabel("Recruiting Class Points")
plt.ylabel("FBS Win Percentage (%)")
plt.ylim(-3, 103)

save_chart("02_recruiting_vs_winning.png")


# ==================================================
# CHART 3: Final model accuracy
# ==================================================

results = results.sort_values(
    "Accuracy", ascending=True
)

colors = [
    navy if model == "Logistic Regression"
    else gray if model == "Baseline"
    else blue
    for model in results["Model"]
]

plt.figure()

bars = plt.barh(
    results["Model"],
    results["Accuracy"] * 100,
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=6
)

plt.title("College Football Prediction Accuracy")
plt.xlabel("2024 Test Accuracy (%)")
plt.xlim(0, 100)

save_chart("03_model_accuracy.png")


# ==================================================
# CHART 4: Impact of financial information
# ==================================================

plt.figure()

colors = [gray, light_blue, blue, navy]

bars = plt.bar(
    financial_impact["Model"],
    financial_impact["Accuracy"] * 100,
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

plt.title("Does Financial Information Improve Predictions?")
plt.ylabel("2024 Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=12)

save_chart("04_financial_impact.png")


# ==================================================
# CHART 5: Logistic Regression coefficients
# ==================================================

feature_names = {
    "talent_diff": "Roster Talent",
    "recruiting_points_diff": "Recruiting Strength",
    "previous_win_pct_diff": "Previous Season Performance",
    "log_expenses_diff": "Football Expenses",
    "log_revenue_diff": "Football Revenue",
    "neutral_site": "Neutral Site"
}

coefficients["Feature"] = (
    coefficients["Feature"].replace(feature_names)
)

coefficients = coefficients.sort_values(
    "Coefficient", ascending=True
)

colors = [
    navy if value >= 0 else red
    for value in coefficients["Coefficient"]
]

plt.figure()

bars = plt.barh(
    coefficients["Feature"],
    coefficients["Coefficient"],
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.3f",
    padding=5
)

plt.axvline(0, color="black", linewidth=1)

plt.title("Factors Associated with Winning")
plt.xlabel("Standardized Logistic Regression Coefficient")
plt.xlim(-0.15, 0.65)

save_chart("05_model_coefficients.png")


# ==================================================
# CHART 6: Correlation heatmap
# ==================================================

features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "log_expenses_diff",
    "log_revenue_diff",
    "neutral_site"
]

# Use training years only
training_data = model_data[
    model_data["season"].between(2021, 2023)
]

correlations = training_data[features].corr()

correlations = correlations.rename(
    index=feature_names,
    columns=feature_names
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlations,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5,
    square=True
)

plt.title("Relationships Between Model Predictors")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

save_chart("06_feature_correlations.png")


# ==================================================
# Additional statistics for the presentation
# ==================================================

print("\nDESCRIPTIVE STATISTICS")

print(
    "Spending and win percentage correlation:",
    round(
        team_data["football_expenses"].corr(
            team_data["win_pct"]
        ), 4
    )
)

print(
    "Recruiting and win percentage correlation:",
    round(
        recruiting_data["points"].corr(
            recruiting_data["win_pct"]
        ), 4
    )
)

print("Financial team-season observations:", len(team_data))
print("Recruiting team-season observations:", len(recruiting_data))

print("\nALL SIX VISUALIZATIONS COMPLETED")
print("Charts saved in:", charts_dir)