import torch

from QwenReranker import QwenReranker       # ← adjust import path if needed

DEVICE = "cpu"
print(f"Scoring on: {DEVICE}")


# model_name = "Qwen/Qwen3-Reranker-0.6B"
model_name = "Qwen/Qwen3-Reranker-4B"


reranker = QwenReranker(model_name, device=DEVICE)

# --------------------------- DATA -------------------------------------------
queries = [
    "Use of chlorthalidone as an alternative to hydrochlorothiazide in hypertension management due to hypokalemia concerns",
]

docs = [
    # Hypertension-related documents
    "Chlorthalidone is effective for treating hypertension, particularly in patients who have experienced hypokalemia from hydrochlorothiazide therapy.",
    "Hydrochlorothiazide is a commonly prescribed diuretic but can sometimes lead to low potassium levels.",
    "Chlorthalidone is not sutable as a substitute of hydrochlorothiazide to treat hypertension. It increases the risk of hypokalemia.",
    "Dose adjustment recommendations suggest transitioning from hydrochlorothiazide to chlorthalidone at a ratio of approximately 25 mg to 12.5 mg daily.",

    # Ibuprofen-related documents
    "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID) frequently used to manage fever, inflammation, and pain.",
    # "Chronic use of ibuprofen in elderly patients has been linked with increased risks of gastrointestinal bleeding and renal impairment.",
    # "Common adverse reactions to ibuprofen include gastrointestinal discomfort, dizziness, and nausea.",
    # "Ibuprofen is contraindicated in patients with severe kidney impairment or those allergic to NSAIDs.",
    # "Clinical studies suggest ibuprofen and acetaminophen are equally effective for fever management in pediatric populations, though ibuprofen may have longer-lasting effects.",

    # # HER2-positive breast-cancer-related documents
    # "Trastuzumab-emtansine (T-DM1) is used in patients with HER2-positive breast cancer previously treated with trastuzumab, due to its similar HER2 targeting mechanism with additional cytotoxic effects.",
    # "Clinical guidelines recommend pertuzumab combined with trastuzumab and chemotherapy as a standard first-line therapy for metastatic HER2-positive breast cancer.",
    # "Trastuzumab-emtansine (T-DM1) has demonstrated significant efficacy in treating metastatic HER2-positive breast cancer patients who have progressed on trastuzumab-based therapy."
]
# ---------------------------------------------------------------------------



for q in queries:
    # 1) get scores
    scores = reranker.score(q, docs)
    # 2) sort docs by descending score
    ranking = sorted(zip(scores, docs), key=lambda x: -x[0])

    print(f"\n=== Query =====================================================")
    print(q)
    print("--------------------------------------------------------------")
    for rank, (s, d) in enumerate(ranking, 1):
        print(f"{rank:2}. score = {s: .4f}  |  {d}")

    print("==============================================================\n")


