import pandas as pd
from pathlib import Path

# Locate data folder
data_dir = Path(__file__).resolve().parent / "data"

# Load datasets
games = pd.read_csv(data_dir / "all_games_2020_2024_clean.csv")
model_data = pd.read_csv(data_dir / "merged_football_data.csv")

# Create home team records
home = games[["season", "home_team", "home_win"]].copy()
home.columns = ["season", "team", "win"]

# Create away team records
away = games[["season", "away_team", "home_win"]].copy()
away.columns = ["season", "team", "win"]
away["win"] = 1 - away["win"]

# Combine home and away records
team_games = pd.concat([home, away], ignore_index=True)

# Calculate season performance for each team
team_stats = team_games.groupby(
    ["season", "team"]
).agg(
    games_played=("win", "count"),
    wins=("win", "sum"),
    win_pct=("win", "mean")
).reset_index()

team_stats["losses"] = (
    team_stats["games_played"] - team_stats["wins"]
)

print("\nTEAM SEASON PERFORMANCE")
print(team_stats.head(15).to_string(index=False))

# Save team season statistics
team_stats.to_csv(
    data_dir / "team_season_performance.csv", index=False
)

# Shift statistics forward one season
previous = team_stats[["season", "team", "win_pct"]].copy()
previous["season"] = previous["season"] + 1

# Prepare home team previous performance
home_previous = previous.rename(columns={
    "team": "home_team",
    "win_pct": "home_previous_win_pct"
})

# Prepare away team previous performance
away_previous = previous.rename(columns={
    "team": "away_team",
    "win_pct": "away_previous_win_pct"
})

# Merge previous-season performance
model_data = model_data.merge(
    home_previous,
    on=["season", "home_team"],
    how="left",
    validate="many_to_one"
)

model_data = model_data.merge(
    away_previous,
    on=["season", "away_team"],
    how="left",
    validate="many_to_one"
)

# Calculate previous performance difference
model_data["previous_win_pct_diff"] = (
    model_data["home_previous_win_pct"]
    - model_data["away_previous_win_pct"]
)

# Check missing values
print("\nMISSING PREVIOUS PERFORMANCE")
print(model_data[[
    "home_previous_win_pct",
    "away_previous_win_pct"
]].isna().sum())

# Preview updated dataset
print("\nUPDATED DATASET")
print(model_data[[
    "season",
    "home_team",
    "away_team",
    "home_previous_win_pct",
    "away_previous_win_pct",
    "previous_win_pct_diff",
    "home_win"
]].head(10).to_string(index=False))

# Final checks
print("\nDataset shape:", model_data.shape)
print("Duplicate game IDs:",
      model_data["game_id"].duplicated().sum())

# Save updated dataset
model_data.to_csv(
    data_dir / "football_with_performance.csv",
    index=False
)

print("\nPerformance data saved successfully.")