import os
import sys
import requests

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

# Last season is included because the copy in the repo stops part-way through it.
# Add the new season here, and to CSV_FILES in the model scripts, each summer.
SEASONS = ["2526", "2627"]


def download_latest_csvs():
    failed = False
    for season in SEASONS:
        filename = f"E0_{season}.csv"
        url = f"https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
        print(f"Downloading {filename} from football-data.co.uk...")
        response = requests.get(url, timeout=30)
        if response.status_code == 200 and b"HomeTeam" in response.content[:500]:
            with open(os.path.join(DATA_DIR, filename), 'wb') as f:
                f.write(response.content)
            print(f"{filename} updated: {len(response.content.splitlines()) - 1} matches")
        else:
            failed = True
            print(f"Failed to download {filename}: HTTP {response.status_code}")
    return not failed


if __name__ == "__main__":
    if not download_latest_csvs():
        sys.exit(1)
