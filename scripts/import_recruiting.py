import pandas as pd
import requests
from pathlib import Path

# API authentication
api_key = input("Enter your API key: ").strip()
headers = {"Authorization": f"Bearer {api_key}"}

# Create data folder
data_dir = Path(__file__).resolve().parent / "data"
data_dir.mkdir(exist_ok=True)

# Download recruiting data
recruiting_data = []

for year in range(2021, 2025):
    print(f"Downloading recruiting data for {year}...")

    response = requests.get(
        "https://api.collegefootballdata.com/recruiting/teams",
        headers=headers,
        params={"year": year},
        timeout=30
    )

    response.raise_for_status()
    recruiting_data.append(pd.DataFrame(response.json()))

# Combine recruiting data
recruiting = pd.concat(recruiting_data, ignore_index=True)

print("\nRECRUITING DATA")
print("Dataset shape:", recruiting.shape)
print(recruiting.head())
print(recruiting.groupby("year").size())
print("Duplicate records:", recruiting.duplicated().sum())

# Save recruiting data
recruiting.to_csv(
    data_dir / "recruiting_2021_2024.csv", index=False
)

# Download roster talent data
talent_data = []

for year in range(2021, 2025):
    print(f"Downloading roster talent for {year}...")

    response = requests.get(
        "https://api.collegefootballdata.com/talent",
        headers=headers,
        params={"year": year},
        timeout=30
    )

    response.raise_for_status()
    talent_data.append(pd.DataFrame(response.json()))

# Combine roster talent data
talent = pd.concat(talent_data, ignore_index=True)

print("\nROSTER TALENT DATA")
print("Dataset shape:", talent.shape)
print(talent.head())
print(talent.groupby("year").size())
print("Duplicate records:", talent.duplicated().sum())

# Save roster talent data
talent.to_csv(
    data_dir / "talent_2021_2024.csv", index=False
)

print("\nAll downloads completed successfully.")
print("Files saved in:", data_dir)