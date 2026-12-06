import pandas as pd

url = (
    "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/"
    "main/schedules/csv/cfb_schedules_2024.csv"
)
games = pd.read_csv(url)

print("Rows and columns:", games.shape)
print(games.head())
fbs_games = games[
    games["home_division"].eq("fbs")
    & games["away_division"].eq("fbs")
    & games["completed"].eq(True)
    & games["season_type"].isin(["regular", "postseason"])
].copy()

print("FBS games before cleaning:", len(fbs_games))
before_cleaning = len(fbs_games)

fbs_games = fbs_games.dropna(subset=["home_points", "away_points"])
fbs_games = fbs_games[
    fbs_games["home_points"] != fbs_games["away_points"]
].copy()
fbs_games = fbs_games.drop_duplicates()

print("Rows removed:", before_cleaning - len(fbs_games))
print("Duplicate game IDs remaining:", fbs_games["game_id"].duplicated().sum())

fbs_games["home_win"] = (
    fbs_games["home_points"] > fbs_games["away_points"]
).astype(int)

print("Total games:", len(fbs_games))
print("Home wins:", fbs_games["home_win"].sum())
print("Away wins:", (fbs_games["home_win"] == 0).sum())


preview_columns = [
    "home_team", "away_team",
    "home_points", "away_points", "home_win"
]

print(fbs_games[preview_columns].head(10).to_string(index=False))

# from pathlib import Path
#
# data_dir = Path("data")
# data_dir.mkdir(exist_ok=True)
# games.to_csv(data_dir / "games_2024_raw.csv", index=False)
# fbs_games.to_csv(data_dir / "games_2024_clean.csv", index=False)
#
# print("Files saved in:", data_dir.resolve())
