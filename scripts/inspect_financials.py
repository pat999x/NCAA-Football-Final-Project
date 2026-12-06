import pandas as pd
from pathlib import Path

# Locate financial data
base_dir = Path(__file__).resolve().parent / "data" / "financials"

# Inspect all four reporting years
for year in range(2020, 2024):

    folder = base_dir / str(year)

    print("\n" + "=" * 60)
    print(f"FINANCIAL REPORT: {year}")
    print("=" * 60)

    # Inspect both Excel files
    for filename in ["InstLevel.xlsx", "Schools.xlsx"]:

        filepath = folder / filename

        if not filepath.exists():
            print(f"Missing file: {filename}")
            continue

        print(f"\nFILE: {filename}")

        # Read workbook information
        excel = pd.ExcelFile(filepath)

        print("Sheets:", excel.sheet_names)

        # Inspect each worksheet
        for sheet in excel.sheet_names:

            df = pd.read_excel(filepath, sheet_name=sheet)

            print(f"\nSheet: {sheet}")
            print("Rows and columns:", df.shape)

            print("\nCOLUMN NAMES:")
            print(df.columns.tolist())

            # Find potentially relevant financial columns
            keywords = [
                "football", "revenue", "expense",
                "operating", "recruit", "sport",
                "institution", "school", "total"
            ]

            matches = [
                col for col in df.columns
                if any(word in str(col).lower() for word in keywords)
            ]

            print("\nRELEVANT COLUMNS:")
            print(matches)

            print("\nFIRST THREE ROWS:")
            print(df.head(3).to_string(index=False))

print("\nFinancial inspection completed.")