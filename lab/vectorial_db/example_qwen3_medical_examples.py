import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------- helpers you already wrote ----------------- #
def format_instruction(query, doc):
    instruction = (
        """
        Given a clinical query, retrieve relevant abstracts that provide evidence supporting the use of
        the indicated drug or therapeutic strategy for the specified clinical condition.
        Relevant abstracts may include information about clinical efficacy, recommended dosing, safety considerations, 
        mechanistic explanations, guidelines, clinical evidence regarding therapeutic substitutions if mentioned in 
        the query, or data explicitly supporting the clinical claim made in the query.
        """
    )

    return (
        "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction.replace("\n", " ").strip(), query=query, doc=doc
        )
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
    batch_scores = model(**inputs).logits[:, -1, :]
    true_vector = batch_scores[:, token_true_id]
    false_vector = batch_scores[:, token_false_id]
    batch_scores = torch.stack([false_vector, true_vector], dim=1)
    scores = torch.nn.functional.log_softmax(batch_scores, dim=1)[:, 1].exp()
    return scores.cpu().tolist()
# -------------------------------------------------------------- #

model_name = "Qwen/Qwen3-Reranker-0.6B"
# model_name = "Qwen/Qwen3-Reranker-4B"


# -------------- model / tokenizer initialisation -------------- #
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(model_name).eval()


token_false_id = tokenizer.convert_tokens_to_ids("no")
token_true_id  = tokenizer.convert_tokens_to_ids("yes")
max_length = 8192

prefix = (
    "<|im_start|>system\nEvaluate whether the provided Document (abstract) contains relevant clinical evidence, "
    "guidelines, or context that supports the clinical claim made in the Query. Relevant information includes "
    "clinical efficacy outcomes, dosage recommendations, safety considerations, mechanistic explanations, or "
    "regional guidelines. Answer strictly with \"yes\" if the Document supports the claim in the Query, and \"no\" "
    "if it does not support, contradicts or is unrelated to the claim.<|im_end|>\n"
    "<|im_start|>user\n"
)
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

prefix_tokens = tokenizer.encode(prefix,  add_special_tokens=False)
suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
# -------------------------------------------------------------- #

# --------------------------- DATA ----------------------------- #
queries = [
    # Original medically-focused queries
    "Use of chlorthalidone as an alternative to hydrochlorothiazide in hypertension management due to hypokalemia concerns",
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
    "Chlorthalidone is not sutable as a substitute of hydrochlorothiazide to treat hypertension. It increases the risk of hypokalemia.",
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
    "Trastuzumab-emtansine (T-DM1) has demonstrated significant efficacy in treating metastatic HER2-positive breast cancer patients who have progressed on trastuzumab-based therapy."
]


docs_by_query = [ docs for _ in queries ]  # replicate docs for each query
# -------------------------------------------------------------- #

# -------------- build flat list of (q, d) pairs --------------- #
pairs     = []
qid_index = []              # keep (q_idx, d_idx) so we can reshape later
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
for q_idx, query in enumerate(queries):
    print(f"\n▶ Query: {query}")
    for d_idx, doc in enumerate(docs_by_query[q_idx]):
        print(f"  • Doc {d_idx+1}: {doc}\n    score = {score_grid[q_idx][d_idx]:.4f}")
