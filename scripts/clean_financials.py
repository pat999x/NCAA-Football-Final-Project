import pandas as pd
from pathlib import Path

# Locate financial data
base_dir = Path(__file__).resolve().parent / "data" / "financials"

financial_data = []

# Load all four financial reporting years
for year in range(2020, 2024):

    filepath = base_dir / str(year) / "Schools.xlsx"

    print(f"Reading financial year {year}...")

    df = pd.read_excel(filepath, sheet_name=0)

    # Keep football records from FBS institutions
    football = df[
        df["Sports"].astype(str).str.strip().str.lower().eq("football")
        & df["classification_name"].astype(str).str.contains(
            "Division I-FBS", case=False, na=False
        )
    ].copy()

    # Keep relevant financial information
    football = football[[
        "unitid",
        "institution_name",
        "classification_name",
        "Sports",
        "TOTAL_REVENUE_ALL",
        "TOTAL_EXPENSE_ALL",
        "TOTAL_OPEXP_INCLCOED"
    ]].copy()

    # Add reporting and football season years
    football["reporting_year"] = year
    football["season"] = year + 1

    financial_data.append(football)

    print(f"Football records: {len(football)}")

# Combine all financial years
financials = pd.concat(financial_data, ignore_index=True)

# Rename columns
financials = financials.rename(columns={
    "TOTAL_REVENUE_ALL": "football_revenue",
    "TOTAL_EXPENSE_ALL": "football_expenses",
    "TOTAL_OPEXP_INCLCOED": "football_operating_expenses"
})

# Check duplicates
print("\nDUPLICATE CHECK")
print(financials.duplicated(["unitid", "reporting_year"]).sum())

# Check missing financial information
print("\nMISSING FINANCIAL VALUES")
print(financials[[
    "football_revenue",
    "football_expenses",
    "football_operating_expenses"
]].isna().sum())

# Display the results
print("\nFOOTBALL FINANCIAL DATA")
print(financials.head(15).to_string(index=False))

print("\nRECORDS BY FOOTBALL SEASON")
print(financials.groupby("season").size())

# Save clean dataset
output_path = base_dir.parent / "football_financials_2021_2024.csv"

financials.to_csv(output_path, index=False)

print("\nFinancial data saved successfully!")
print("Location:", output_path)
print("Dataset shape:", financials.shape)