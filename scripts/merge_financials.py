import pandas as pd
import numpy as np
import re
import unicodedata
from pathlib import Path

# Locate data folder
data_dir = Path(__file__).resolve().parent / "data"

# Load datasets
games = pd.read_csv(data_dir / "football_with_performance.csv")
financials = pd.read_csv(
    data_dir / "football_financials_2021_2024.csv"
)
mapping = pd.read_csv(data_dir / "school_mapping.csv")

# Standardize institution names
def normalize(name):
    name = unicodedata.normalize("NFKD", str(name))
    name = name.encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", name.lower())

financials["name_key"] = (
    financials["institution_name"].apply(normalize)
)

# Manual school mappings
manual_mapping = {
    "App State": "Appalachian State University",
    "BYU": "Brigham Young University",
    "Bowling Green": "Bowling Green State University-Main Campus",
    "Buffalo": "University at Buffalo",
    "Charlotte": "University of North Carolina at Charlotte",
    "Colorado": "University of Colorado Boulder",
    "Colorado State": "Colorado State University-Fort Collins",
    "Georgia Tech": "Georgia Institute of Technology-Main Campus",
    "Hawai'i": "University of Hawaii at Manoa",
    "Illinois": "University of Illinois Urbana-Champaign",
    "Indiana": "Indiana University-Bloomington",
    "Jacksonville State": "Jacksonville State University",
    "James Madison": "James Madison University",
    "Kennesaw State": "Kennesaw State University",
    "Kent State": "Kent State University at Kent",
    "LSU": "Louisiana State University and Agricultural & Mechanical College",
    "Louisiana": "University of Louisiana at Lafayette",
    "Maryland": "University of Maryland-College Park",
    "Massachusetts": "University of Massachusetts-Amherst",
    "Miami (OH)": "Miami University-Oxford",
    "Michigan": "University of Michigan-Ann Arbor",
    "Middle Tennessee": "Middle Tennessee State University",
    "Minnesota": "University of Minnesota-Twin Cities",
    "Missouri": "University of Missouri-Columbia",
    "NC State": "North Carolina State University at Raleigh",
    "Nebraska": "University of Nebraska-Lincoln",
    "Nevada": "University of Nevada-Reno",
    "North Carolina": "University of North Carolina at Chapel Hill",
    "Oklahoma": "University of Oklahoma-Norman Campus",
    "Ole Miss": "University of Mississippi",
    "Penn State": "Pennsylvania State University-Main Campus",
    "Pittsburgh": "University of Pittsburgh-Pittsburgh Campus",
    "Rutgers": "Rutgers University-New Brunswick",
    "SMU": "Southern Methodist University",
    "Sam Houston": "Sam Houston State University",
    "San José State": "San Jose State University",
    "South Carolina": "University of South Carolina-Columbia",
    "Southern Miss": "University of Southern Mississippi",
    "TCU": "Texas Christian University",
    "Tennessee": "The University of Tennessee-Knoxville",
    "Texas": "The University of Texas at Austin",
    "Texas A&M": "Texas A & M University-College Station",
    "Tulane": "Tulane University of Louisiana",
    "UCF": "University of Central Florida",
    "UConn": "University of Connecticut",
    "UL Monroe": "University of Louisiana at Monroe",
    "UNLV": "University of Nevada-Las Vegas",
    "UTEP": "The University of Texas at El Paso",
    "UTSA": "The University of Texas at San Antonio",
    "Virginia Tech": "Virginia Polytechnic Institute and State University",
    "Washington": "University of Washington-Seattle Campus",
    "Wisconsin": "University of Wisconsin-Madison"
}

# Alternative institution names
alternatives = {
    "Penn State": ["The Pennsylvania State University"],
    "LSU": ["Louisiana State University"],
    "Georgia Tech": ["Georgia Institute of Technology"],
    "Illinois": ["University of Illinois at Urbana-Champaign"],
    "North Carolina": ["University of North Carolina-Chapel Hill"],
    "NC State": ["North Carolina State University"],
    "Virginia Tech": ["Virginia Tech"]
}

# Resolve remaining school mappings
for team, institution in manual_mapping.items():

    names = [institution] + alternatives.get(team, [])
    keys = [normalize(name) for name in names]

    matches = financials[
        financials["name_key"].isin(keys)
    ]

    if matches["unitid"].nunique() == 1:

        row = matches.iloc[0]

        mapping.loc[
            mapping["team"] == team,
            ["unitid", "institution_name", "status"]
        ] = [
            row["unitid"],
            row["institution_name"],
            "Matched"
        ]

# Check completed mappings
matched = mapping[
    mapping["status"] == "Matched"
].copy()

assert not matched["team"].duplicated().any()
assert not matched["unitid"].duplicated().any()

print("\nSCHOOL MATCHING RESULTS")
print(mapping["status"].value_counts())

print("\nUNMATCHED SCHOOLS")
print(mapping.loc[
    mapping["status"] != "Matched", "team"
].to_string(index=False))

# Save updated mapping
mapping.to_csv(
    data_dir / "school_mapping_final.csv",
    index=False
)

# Attach football team names to financial records
financials = financials.merge(
    matched[["team", "unitid"]],
    on="unitid",
    how="inner",
    validate="many_to_one"
)

# Select relevant columns
financials = financials[[
    "season",
    "team",
    "football_revenue",
    "football_expenses",
    "football_operating_expenses"
]].copy()

# Prepare home financial records
home_financials = financials.rename(columns={
    "team": "home_team",
    "football_revenue": "home_revenue",
    "football_expenses": "home_expenses",
    "football_operating_expenses": "home_operating_expenses"
})

# Prepare away financial records
away_financials = financials.rename(columns={
    "team": "away_team",
    "football_revenue": "away_revenue",
    "football_expenses": "away_expenses",
    "football_operating_expenses": "away_operating_expenses"
})

# Merge home team financials
games = games.merge(
    home_financials,
    on=["season", "home_team"],
    how="left",
    validate="many_to_one"
)

# Merge away team financials
games = games.merge(
    away_financials,
    on=["season", "away_team"],
    how="left",
    validate="many_to_one"
)

# Calculate financial differences
games["expenses_diff"] = (
    games["home_expenses"] - games["away_expenses"]
)

games["revenue_diff"] = (
    games["home_revenue"] - games["away_revenue"]
)

games["operating_expenses_diff"] = (
    games["home_operating_expenses"]
    - games["away_operating_expenses"]
)

# Calculate logged spending difference
games["log_expenses_diff"] = (
    np.log(games["home_expenses"].where(games["home_expenses"] > 0))
    - np.log(games["away_expenses"].where(games["away_expenses"] > 0))
)

# Check financial coverage
print("\nMISSING FINANCIAL VALUES")
print(games[[
    "home_expenses",
    "away_expenses",
    "home_revenue",
    "away_revenue"
]].isna().sum())

# Count games with complete financial information
complete = games.dropna(subset=["log_expenses_diff"])

print("\nFINANCIAL COVERAGE BY SEASON")
coverage = pd.DataFrame({
    "total_games": games.groupby("season").size(),
    "games_with_financials": complete.groupby("season").size()
}).fillna(0)

print(coverage)

print("\nGames with complete financial data:", len(complete))
print("Coverage:", round(len(complete) / len(games) * 100, 2), "%")

# Display merged data
print("\nMERGED FINANCIAL DATA")
print(games[[
    "season",
    "home_team",
    "away_team",
    "home_expenses",
    "away_expenses",
    "expenses_diff",
    "home_win"
]].head(10).to_string(index=False))

# Final checks
assert not games["game_id"].duplicated().any()

print("\nFinal dataset shape:", games.shape)

# Save datasets
games.to_csv(
    data_dir / "football_with_financials.csv",
    index=False
)

financials.to_csv(
    data_dir / "matched_team_financials.csv",
    index=False
)

print("\nFinancial merge completed successfully.")