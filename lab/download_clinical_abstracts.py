import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# ========== 1. Setup and Configuration ==========

load_dotenv()

REPO_PATH = os.getenv("REPO_PATH")
PUBMED_API_KEY = os.getenv("PUBMED_API_KEY")
PUBMED_EMAIL = os.getenv("PUBMED_EMAIL")
sys.path.append(REPO_PATH)

from src.PubMedAPIQuery import PubMedAPIQuery

# Output root setup
output_root = Path(REPO_PATH) / "data"
output_root.mkdir(exist_ok=True)

# ========== 2. Utility Functions ==========

def save_paper_group(group, date, out_root):
    """Save a group of papers to a JSONL file, organized by year/date."""
    if not group:
        return
    year = date[:4]
    year_folder = out_root / year
    year_folder.mkdir(exist_ok=True)
    jsonl_path = year_folder / f"{date}.jsonl"
    print(f"Saving {len(group)} papers for date: {date} in year: {year}")
    with open(jsonl_path, "w") as f:
        for p in group:
            # Use toJSON if available, else use __dict__
            record = p.toJSON() if hasattr(p, "toJSON") else p.__dict__
            f.write(json.dumps(record) + "\n")


pubmed_api = PubMedAPIQuery(data_folder=output_root)
older_date = "2010/01/01"
newer_date = None
results = pubmed_api.query(older_date=older_date, newer_date=newer_date)

current_date = None
current_group = []

for paper, day_str in results:
    pub_date = day_str


    if current_date is None:
        current_date = pub_date

    if pub_date != current_date:
        save_paper_group(current_group, current_date, output_root)
        current_group = []
        current_date = pub_date

    current_group.append(paper)

# Save the last group
if current_group:
    save_paper_group(current_group, current_date, output_root)

