import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ----------------- helpers you already wrote ----------------- #
def format_instruction(query, doc):
    instruction = """
        Given a clinical query, retrieve relevant abstracts that provide evidence supporting the use of
        the indicated drug or therapeutic strategy for the specified clinical condition.
        Relevant abstracts may include information about clinical efficacy, recommended dosing, safety considerations, 
        mechanistic explanations, guidelines, clinical evidence regarding therapeutic substitutions if mentioned in 
        the query, or data explicitly supporting the clinical claim made in the query.
        """

    return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
        instruction=instruction.replace("\n", " ").strip(), query=query, doc=doc
    )


def process_inputs(pairs):
    inputs = tokenizer(
        pairs,
        padding=False,
        truncation="longest_first",
        return_attention_mask=False,
        max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
    )
    for i, ele in enumerate(inputs["input_ids"]):
        inputs["input_ids"][i] = prefix_tokens + ele + suffix_tokens
    inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=max_length)
    for key in inputs:
        inputs[key] = inputs[key].to(model.device)
    return inputs


@torch.no_grad()
def compute_logits(inputs):
    logits = model(**inputs).logits[:, -1, :]  # shape: [batch, vocab]
    supports_vec = logits[:, token_supports_id]
    irrelevant_vec = logits[:, token_irrelevant_id]
    contradicts_vec = logits[:, token_contradicts_id]

    stacked = torch.stack([supports_vec, contradicts_vec, irrelevant_vec], dim=1)
    probs = torch.softmax(stacked, dim=1)  # shape: [batch, 3]
    return probs.cpu()  # Tensor is easier than list later on


model_name = "Qwen/Qwen3-Reranker-0.6B"
# model_name = "Qwen/Qwen3-Reranker-4B"


# -------------- model / tokenizer initialisation -------------- #
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(model_name).eval()


token_supports_id = tokenizer.convert_tokens_to_ids("supports")
token_irrelevant_id = tokenizer.convert_tokens_to_ids("neutral")  # ← name clearer than “neutral” here
token_contradicts_id = tokenizer.convert_tokens_to_ids("against")

max_length = 8192

prefix = (
    "<|im_start|>system\n"
    "Evaluate whether the provided Document (abstract) contains relevant clinical evidence, guidelines, or "
    "context with respect to the clinical claim made in the Query. "
    "Reply with exactly one of the three labels below on a **single line**:\n"
    "- supports     – the document provides evidence that supports or is consistent with the claim\n"
    "- neutral   – the document is unrelated to the claim or offers no bearing on it\n"
    "- against  – the document actively refutes or conflicts with the claim\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
)
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
# suffix = "<|im_end|>\n<|im_start|>assistant\n"

prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
# -------------------------------------------------------------- #

# --------------------------- DATA ----------------------------- #
queries = [
    # Original medically-focused queries
    "Chlorthalidone is as an alternative to hydrochlorothiazide in hypertension. Chlorthalidone treatment does not trigger hypokalemia.",
    # "Use of ibuprofen to reduce body temperature",
    # # Additional medically-focused queries
    # "Can chlorthalidone replace hydrochlorothiazide in hypertensive adults experiencing low potassium levels?",
    # "Effectiveness of ibuprofen in managing fever symptoms",
    # "Clinical recommendations for replacing pertuzumab with trastuzumab-emtansine (T-DM1) in HER2-positive breast cancer patients",
    # "Safety concerns associated with chronic ibuprofen use in elderly patients",
    # "Recommended dose adjustments for chlorthalidone in patients previously treated with hydrochlorothiazide",
    # "Mechanistic rationale for using trastuzumab-emtansine (T-DM1) as a substitute for trastuzumab in HER2-positive metastatic breast cancer",
    # "Ibuprofen versus acetaminophen for fever management in pediatric patients",
    # "Evidence supporting the efficacy of pertuzumab-based therapies in HER2-positive breast cancer treatment"
]

docs = [
    # Hypertension-related documents
    "Chlorthalidone is effective for treating hypertension, particularly in patients who have experienced hypokalemia from hydrochlorothiazide therapy.",
    "Hydrochlorothiazide is a commonly prescribed diuretic but can sometimes lead to low potassium levels.",
    "Chlorthalidone is not an alternative to hydrochlorothiazide to treat hypertension. It increases the risk of hypokalemia.",
    "Dose adjustment recommendations suggest transitioning from hydrochlorothiazide to chlorthalidone at a ratio of approximately 25 mg to 12.5 mg daily.",
    # Ibuprofen-related documents
    "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID) frequently used to manage fever, inflammation, and pain.",
    "Chronic use of ibuprofen in elderly patients has been linked with increased risks of gastrointestinal bleeding and renal impairment.",
    "Common adverse reactions to ibuprofen include gastrointestinal discomfort, dizziness, and nausea.",
    "Ibuprofen is contraindicated in patients with severe kidney impairment or those allergic to NSAIDs.",
    "Clinical studies suggest ibuprofen and acetaminophen are equally effective for fever management in pediatric populations, though ibuprofen may have longer-lasting effects.",
    # HER2-positive breast cancer treatment documents
    "Trastuzumab-emtansine (T-DM1) is used in patients with HER2-positive breast cancer previously treated with trastuzumab, due to its similar HER2 targeting mechanism with additional cytotoxic effects.",
    "Clinical guidelines recommend pertuzumab combined with trastuzumab and chemotherapy as a standard first-line therapy for metastatic HER2-positive breast cancer.",
    "Trastuzumab-emtansine (T-DM1) has demonstrated significant efficacy in treating metastatic HER2-positive breast cancer patients who have progressed on trastuzumab-based therapy.",
]


docs_by_query = [docs for _ in queries]  # replicate docs for each query
# -------------------------------------------------------------- #

# -------------- build flat list of (q, d) pairs --------------- #
pairs = []
qid_index = []  # keep (q_idx, d_idx) so we can reshape later
for q_idx, (query, doc_list) in enumerate(zip(queries, docs_by_query)):
    for d_idx, doc in enumerate(doc_list):
        pairs.append(format_instruction(query, doc))
        qid_index.append((q_idx, d_idx))
# -------------------------------------------------------------- #

# ---------------- run the reranker in one shot ---------------- #
inputs = process_inputs(pairs)
scores = compute_logits(inputs)
# -------------------------------------------------------------- #

# -------------- reshape scores back to a 2-D grid ------------- #
max_docs_per_query = max(len(lst) for lst in docs_by_query)
score_grid = [[None] * max_docs_per_query for _ in range(len(queries))]
for (q_idx, d_idx), s in zip(qid_index, scores):
    score_grid[q_idx][d_idx] = s
# -------------------------------------------------------------- #

# -------------------------- print nicely ---------------------- #

labels = ["supports", "contradicts", "irrelevant"]


for q_idx, query in enumerate(queries):
    print(f"\n▶ Query: {query}")
    for d_idx, doc in enumerate(docs_by_query[q_idx]):
        p = score_grid[q_idx][d_idx].numpy()  # shape (3,)
        pred = labels[int(p.argmax())]
        print(f"  • Doc {d_idx + 1}: {doc}")
        print(f"    supports={p[0]:.2%}, irrelevant={p[1]:.2%}, contradicts={p[2]:.2%} → {pred}")


def inspect_token(word: str):
    ids = tokenizer.encode(word, add_special_tokens=False)
    s   = tokenizer.decode(ids)
    print(f'"{word}": {ids}  ⟶  "{s}"')

for w in ["supports", "against"]:
    inspect_token(w)