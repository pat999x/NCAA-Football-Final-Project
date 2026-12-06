import pandas as pd
from pathlib import Path

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

base_url = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/schedules/csv/"

seasons = [2020, 2021, 2022, 2023, 2024]
datasets = []

for year in seasons:
    df = pd.read_csv(f"{base_url}cfb_schedules_{year}.csv")
    datasets.append(df)
    print(f"{year}: {len(df)} games downloaded")

    all_games = pd.concat(datasets, ignore_index=True)

    print("Combined dataset:", all_games.shape)
    print(all_games["season"].value_counts().sort_index())

    fbs_games = all_games[
        all_games["home_division"].eq("fbs")
        & all_games["away_division"].eq("fbs")
        & all_games["completed"].eq(True)
        & all_games["season_type"].isin(["regular", "postseason"])
        ].copy()

    fbs_games = fbs_games.dropna(subset=["home_points", "away_points"])
    fbs_games = fbs_games[fbs_games["home_points"] != fbs_games["away_points"]]
    fbs_games = fbs_games.drop_duplicates()

    fbs_games["home_win"] = (
            fbs_games["home_points"] > fbs_games["away_points"]
    ).astype(int)

    print("Total cleaned games:", len(fbs_games))
    print("Duplicate game IDs:", fbs_games["game_id"].duplicated().sum())
    print(fbs_games["season"].value_counts().sort_index())

    all_games.to_csv(data_dir / "all_games_2020_2024_raw.csv", index=False)
    fbs_games.to_csv(data_dir / "all_games_2020_2024_clean.csv", index=False)

    print("Master datasets saved successfully.")