import pathlib

import requests

drug = "trastuzumab"  # generic or brand
q = {
    "drug_name": drug,
    "name_type": "generic",  # "brand" or "both" also valid
    "pagesize": 1,
}
resp = requests.get("https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json", params=q, timeout=30)
resp.raise_for_status()
data = resp.json()["data"]
setid = data[0]["setid"]

# Download PDF
pdf_url = f"https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={setid}"
pdf_bytes = requests.get(pdf_url, timeout=60).content
pathlib.Path("label.pdf").write_bytes(pdf_bytes)

# Download SPL XML
xml_url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
xml_bytes = requests.get(xml_url, timeout=60).content
pathlib.Path("label.xml").write_bytes(xml_bytes)

print("Saved label.pdf and label.xml", setid)


import requests

brand = "trastuzumab"
params = {"search": f'openfda.generic_name:"{brand}"', "limit": 1}
r = requests.get("https://api.fda.gov/drug/label.json", params=params, timeout=30)
r.raise_for_status()
hit = r.json()["results"][0]
set_id = hit["set_id"]  # or hit["openfda"]["spl_set_id"][0] if present

pdf_url = f"https://dailymed.nlm.nih.gov/dailymed/downloadpdffile.cfm?setId={set_id}"
print("DailyMed PDF:", pdf_url)
# save pdf
pdf_bytes = requests.get(pdf_url, timeout=60).content
pathlib.Path("label_fda.pdf").write_bytes(pdf_bytes)
