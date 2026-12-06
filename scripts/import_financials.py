import requests
from pathlib import Path
from zipfile import ZipFile

# Create financial data folder
data_dir = Path(__file__).resolve().parent / "data"
financial_dir = data_dir / "financials"
financial_dir.mkdir(parents=True, exist_ok=True)

# Government data download endpoint
url = "https://ope.ed.gov/athletics/api/dataFiles/file"

# Download four academic years
for year in range(2020, 2024):

    filename = f"EADA_{year - 1}-{year}.zip"
    zip_path = financial_dir / filename

    print(f"\nDownloading {filename}...", flush=True)

    if not zip_path.exists():
        response = requests.get(
            url,
            params={"fileName": filename},
            timeout=120
        )
        response.raise_for_status()
        zip_path.write_bytes(response.content)

    # Extract annual files
    extract_dir = financial_dir / str(year)
    extract_dir.mkdir(exist_ok=True)

    with ZipFile(zip_path) as archive:
        archive.extractall(extract_dir)

        print("Files extracted:")
        for name in archive.namelist():
            print(name)

print("\nFinancial downloads completed.")
print("Files saved in:", financial_dir)