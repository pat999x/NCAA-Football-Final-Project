import pandas as pd
import re
from pathlib import Path
from difflib import SequenceMatcher

# Locate files
data_dir = Path(__file__).resolve().parent / "data"
financial_dir = data_dir / "financials"

# Load unmatched schools
mapping = pd.read_csv(data_dir / "school_mapping.csv")

unmatched = mapping[
    mapping["status"] == "Needs review"
]["team"].tolist()

# Standardize names for comparison
def normalize(name):
    name = str(name).lower()
    name = re.sub(
        r"\b(the|university|of|main|campus)\b",
        "",
        name
    )
    name = re.sub(r"[^a-z0-9]", "", name)
    return name

# Collect actual EADA football records
all_schools = []

for year in range(2020, 2024):

    filepath = financial_dir / str(year) / "Schools.xlsx"

    df = pd.read_excel(
        filepath,
        usecols=[
            "unitid",
            "institution_name",
            "classification_name",
            "Sports"
        ]
    )

    football = df[
        df["Sports"].astype(str).str.strip().str.lower()
        == "football"
    ].copy()

    football["reporting_year"] = year

    all_schools.append(football)

# Combine all years
eada = pd.concat(all_schools, ignore_index=True)

# Create unique school list
school_list = eada.groupby(
    ["unitid", "institution_name", "classification_name"]
)["reporting_year"].apply(
    lambda x: ", ".join(map(str, sorted(x.unique())))
).reset_index(name="years_available")

# Rank actual EADA candidates
results = []

for team in unmatched:

    team_name = normalize(team)

    candidates = []

    for _, school in school_list.iterrows():

        score = SequenceMatcher(
            None,
            team_name,
            normalize(school["institution_name"])
        ).ratio()

        candidates.append({
            "team": team,
            "candidate": school["institution_name"],
            "unitid": school["unitid"],
            "classification": school["classification_name"],
            "years_available": school["years_available"],
            "similarity": round(score, 3)
        })

    candidates = sorted(
        candidates,
        key=lambda x: x["similarity"],
        reverse=True
    )[:5]

    results.extend(candidates)

# Save review file
review = pd.DataFrame(results)

review.to_csv(
    data_dir / "school_mapping_candidates.csv",
    index=False
)

# Display suggestions
for team in unmatched:

    print("\n" + "=" * 50)
    print("FOOTBALL TEAM:", team)

    print(
        review[review["team"] == team][
            ["candidate", "classification",
             "years_available", "similarity"]
        ].to_string(index=False)
    )

print("\nCandidate review saved successfully.")