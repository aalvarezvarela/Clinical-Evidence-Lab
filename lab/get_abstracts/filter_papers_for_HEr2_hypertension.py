import json
import os
from tqdm import tqdm

# Define keyword sets
her2_keywords = [
    "her2", "erbB-2", "erbb2", "human epidermal growth factor receptor 2"
]
hypertension_keywords = [
    "hypertension", "high blood pressure", "elevated blood pressure", "arterial hypertension"
]

luminala_keywords = [
    "luminal A", "luminal-a", "luminal a subtype", "luminal A subtype", "luminala"
]

# Normalize keywords to lowercase
all_keywords = set(k.lower() for k in her2_keywords + hypertension_keywords+ luminala_keywords)

# Directory to search
year = "2013"
root_dir = f"/home/adrian_alvarez/Projects/Watson-Holmes-Lab/data/{year}/"

filter_paper_output_path = "/home/adrian_alvarez/Projects/Watson-Holmes-Lab/data/filtered/"
os.makedirs(filter_paper_output_path, exist_ok=True)
filtered_papers = []

# Gather all .jsonl files first for tqdm progress bar
jsonl_files = []
for dirpath, _, filenames in os.walk(root_dir):
    for filename in filenames:
        if filename.endswith(".jsonl"):
            jsonl_files.append(os.path.join(dirpath, filename))

for input_path in tqdm(jsonl_files, desc="Processing files"):
    with open(input_path, "r", encoding="utf-8") as infile:
        for line in infile:
            try:
                outer = json.loads(line.strip())  # this gives you an escaped JSON string
                # Then decode the actual dictionary
                data = json.loads(outer)
                abstract = data.get("abstract", "")
                if abstract and any(keyword in abstract.lower() for keyword in all_keywords):
                    filtered_papers.append(data)
            except json.JSONDecodeError:
                continue  # Skip lines that are not valid JSON

print(f"Found {len(filtered_papers)} papers matching the criteria.")
# Save the filtered papers to a new JSONL file
output_path = os.path.join(filter_paper_output_path, f"filtered_papers_{year}_{her2_keywords[0]}_{hypertension_keywords[0]}_{luminala_keywords[0]}.jsonl")
with open(output_path, "w", encoding="utf-8") as outfile:
    for paper in filtered_papers:
        json.dump(paper, outfile, ensure_ascii=False)
        outfile.write("\n")
print(f"Filtered papers saved to {output_path}")