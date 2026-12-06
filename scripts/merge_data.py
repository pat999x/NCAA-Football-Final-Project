import pandas as pd
from pathlib import Path

# Locate data folder
data_dir = Path(__file__).resolve().parent / "data"

# Load datasets
games = pd.read_csv(data_dir / "all_games_2020_2024_clean.csv")
recruiting = pd.read_csv(data_dir / "recruiting_2021_2024.csv")
talent = pd.read_csv(data_dir / "talent_2021_2024.csv")

print("Games:", games.shape)
print("Recruiting:", recruiting.shape)
print("Talent:", talent.shape)

# Check unique team-year records
assert not recruiting.duplicated(["year", "team"]).any()
assert not talent.duplicated(["year", "team"]).any()

# Combine recruiting and roster talent
teams = recruiting.merge(
    talent,
    on=["year", "team"],
    how="outer",
    validate="one_to_one"
)

print("\nCOMBINED TEAM DATA")
print(teams.head())

# Select modeling seasons
model_data = games[games["season"].between(2021, 2024)].copy()

# Prepare home team information
home_data = teams.rename(columns={
    "year": "season",
    "team": "home_team",
    "rank": "home_recruiting_rank",
    "points": "home_recruiting_points",
    "talent": "home_talent"
})

# Prepare away team information
away_data = teams.rename(columns={
    "year": "season",
    "team": "away_team",
    "rank": "away_recruiting_rank",
    "points": "away_recruiting_points",
    "talent": "away_talent"
})

# Merge home team information
model_data = model_data.merge(
    home_data,
    on=["season", "home_team"],
    how="left",
    validate="many_to_one"
)

# Merge away team information
model_data = model_data.merge(
    away_data,
    on=["season", "away_team"],
    how="left",
    validate="many_to_one"
)

# Create comparison variables
model_data["recruiting_points_diff"] = (
    model_data["home_recruiting_points"]
    - model_data["away_recruiting_points"]
)

model_data["talent_diff"] = (
    model_data["home_talent"]
    - model_data["away_talent"]
)

model_data["recruiting_rank_advantage"] = (
    model_data["away_recruiting_rank"]
    - model_data["home_recruiting_rank"]
)

# Inspect missing values
features = [
    "home_recruiting_rank",
    "away_recruiting_rank",
    "home_recruiting_points",
    "away_recruiting_points",
    "home_talent",
    "away_talent"
]

print("\nMISSING VALUES")
print(model_data[features].isna().sum())

# Identify unmatched schools
print("\nUNMATCHED HOME TEAMS")
print(model_data.loc[
    model_data["home_talent"].isna(), "home_team"
].unique())

print("\nUNMATCHED AWAY TEAMS")
print(model_data.loc[
    model_data["away_talent"].isna(), "away_team"
].unique())

# Preview combined dataset
preview = [
    "season",
    "home_team",
    "away_team",
    "home_talent",
    "away_talent",
    "talent_diff",
    "recruiting_points_diff",
    "home_win"
]

print("\nMERGED DATA PREVIEW")
print(model_data[preview].head(10).to_string(index=False))

# Final checks
print("\nFINAL DATASET")
print("Shape:", model_data.shape)
print("Duplicate game IDs:", model_data["game_id"].duplicated().sum())
print("Games by season:")
print(model_data.groupby("season").size())

# Save combined dataset
model_data.to_csv(
    data_dir / "merged_football_data.csv",
    index=False
)

print("\nMerged dataset saved successfully.")