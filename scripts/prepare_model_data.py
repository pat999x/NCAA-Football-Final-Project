import pandas as pd
import numpy as np
from pathlib import Path

# Locate data folder
data_dir = Path(__file__).resolve().parent / "data"

# Load merged dataset
df = pd.read_csv(data_dir / "football_with_financials.csv")

print("Original dataset:", df.shape)

# Create logged revenue difference
df["log_revenue_diff"] = (
    np.log(df["home_revenue"].where(df["home_revenue"] > 0))
    - np.log(df["away_revenue"].where(df["away_revenue"] > 0))
)

# Convert neutral-site indicator to numeric
df["neutral_site"] = df["neutral_site"].map({
    True: 1,
    False: 0
})

# Select independent variables
features = [
    "talent_diff",
    "recruiting_points_diff",
    "previous_win_pct_diff",
    "log_expenses_diff",
    "log_revenue_diff",
    "neutral_site"
]

# Select target variable
target = "home_win"

# Keep relevant columns
columns = [
    "game_id",
    "season",
    "home_team",
    "away_team"
] + features + [target]

model_data = df[columns].copy()

# Inspect missing values
print("\nMISSING VALUES BEFORE CLEANING")
print(model_data.isna().sum())

# Remove games without financial information
model_data = model_data.dropna(subset=[
    "log_expenses_diff",
    "log_revenue_diff",
    target
]).copy()

# Other missing predictors will be imputed
# using training data during modeling

# Check dataset
print("\nFINAL MODELING DATASET")
print("Shape:", model_data.shape)
print("Duplicate games:",
      model_data["game_id"].duplicated().sum())

print("\nGAMES BY SEASON")
print(model_data.groupby("season").size())

print("\nREMAINING MISSING VALUES")
print(model_data.isna().sum())

print("\nSUMMARY STATISTICS")
print(model_data[features].describe().round(3))

print("\nTARGET DISTRIBUTION")
print(model_data[target].value_counts(normalize=True))

print("\nDATA PREVIEW")
print(model_data.head(10).to_string(index=False))

# Save final modeling dataset
model_data.to_csv(
    data_dir / "final_model_data.csv",
    index=False
)

print("\nModeling dataset saved successfully.")