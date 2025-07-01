import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ----------------- helpers you already wrote ----------------- #
def format_instruction(instruction, query, doc):
    if instruction is None:
        instruction = (
            "Given a web search query, retrieve relevant passages that answer the query"
        )
    return (
        "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=instruction, query=query, doc=doc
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

# -------------- model / tokenizer initialisation -------------- #
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B", padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B").eval()

token_false_id = tokenizer.convert_tokens_to_ids("no")
token_true_id  = tokenizer.convert_tokens_to_ids("yes")
max_length = 8192

prefix = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    "\"no\".<|im_end|>\n<|im_start|>user\n"
)
suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

prefix_tokens = tokenizer.encode(prefix,  add_special_tokens=False)
suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)
# -------------------------------------------------------------- #

# --------------------------- DATA ----------------------------- #
queries = [
    "What is the capital of China?",
    "Explain gravity",
    "Side effects of Ibuprofen"
]

docs_by_query = [
    [
        "The capital of China is Beijing.",
        "Shanghai is the most populous city in China.",
        "The Capital of Spain is Madrid.",
        "The capital of France is Beijing.",
        "The capital of China is Paris.",
        "The capital of China is Shanghai.",
    ],
    [
        "Gravity is a force that attracts two bodies towards each other. "
        "It gives weight to physical objects and is responsible for the movement of planets around the sun.",
        "Quantum mechanics describes physical phenomena at nanoscopic scales.",
    ],
    [
        "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID) used to reduce fever, pain, and inflammation.",
        "Common side effects of Ibuprofen include stomach upset, nausea, and dizziness.",
        "Ibuprofen can cause severe allergic reactions in some individuals.",
        "Ibuprofen is not recommended for people with certain medical conditions.",
    ]
]
# -------------------------------------------------------------- #

# -------------- build flat list of (q, d) pairs --------------- #
task = "Given a web search query, retrieve relevant passages that answer the query"

pairs     = []
qid_index = []              # keep (q_idx, d_idx) so we can reshape later
for q_idx, (query, doc_list) in enumerate(zip(queries, docs_by_query)):
    for d_idx, doc in enumerate(doc_list):
        pairs.append(format_instruction(task, query, doc))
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
