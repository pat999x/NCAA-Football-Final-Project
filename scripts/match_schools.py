import pandas as pd
import re
from difflib import get_close_matches
from pathlib import Path

# Locate data folder
data_dir = Path(__file__).resolve().parent / "data"

# Load datasets
games = pd.read_csv(data_dir / "football_with_performance.csv")
financials = pd.read_csv(
    data_dir / "football_financials_2021_2024.csv"
)

# Get unique football team names
teams = sorted(
    set(games["home_team"]) | set(games["away_team"])
)

# Get unique financial institution names
schools = financials[
    ["unitid", "institution_name"]
].drop_duplicates()

# Standardize names for comparison
def normalize(name):
    name = name.lower()
    name = re.sub(r"\b(the|university|of|main|campus)\b", "", name)
    name = re.sub(r"[^a-z0-9]", "", name)
    return name

schools["normalized"] = schools["institution_name"].apply(normalize)

# Known university name differences
manual_mapping = {
    "Alabama": "The University of Alabama",
    "UAB": "University of Alabama at Birmingham",
    "Arizona State": "Arizona State University-Tempe",
    "Arkansas State": "Arkansas State University-Main Campus",
    "Fresno State": "California State University-Fresno",
    "California": "University of California-Berkeley",
    "UCLA": "University of California-Los Angeles",
    "USC": "University of Southern California"
}

# Match football teams to financial institutions
matches = []

for team in teams:

    matched = schools.iloc[0:0]
    suggestion = ""

    if team in manual_mapping:
        matched = schools[
            schools["institution_name"] == manual_mapping[team]
        ]

    if matched.empty:
        matched = schools[
            schools["normalized"] == normalize(team)
        ]

    if matched["unitid"].nunique() == 1:
        row = matched.iloc[0]

        matches.append({
            "team": team,
            "unitid": row["unitid"],
            "institution_name": row["institution_name"],
            "status": "Matched",
            "suggestion": ""
        })

    else:
        possible = get_close_matches(
            normalize(team),
            schools["normalized"].unique(),
            n=3,
            cutoff=0.4
        )

        suggestion = " | ".join(
            schools.loc[
                schools["normalized"].isin(possible),
                "institution_name"
            ].unique()
        )

        matches.append({
            "team": team,
            "unitid": None,
            "institution_name": None,
            "status": "Needs review",
            "suggestion": suggestion
        })

# Create mapping table
mapping = pd.DataFrame(matches)

print("\nSCHOOL MATCHING RESULTS")
print(mapping["status"].value_counts())

print("\nSUCCESSFUL MATCHES")
print(
    mapping[mapping["status"] == "Matched"]
    [["team", "institution_name"]]
    .to_string(index=False)
)

print("\nSCHOOLS NEEDING REVIEW")
print(
    mapping[mapping["status"] == "Needs review"]
    [["team", "suggestion"]]
    .to_string(index=False)
)

# Save mapping for review
mapping.to_csv(
    data_dir / "school_mapping.csv",
    index=False
)

print("\nTotal football teams:", len(teams))
print("School mapping saved successfully.")