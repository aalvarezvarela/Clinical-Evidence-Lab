import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple, Union

class ClinicalEvidenceReranker:
    """
    Thin wrapper around Qwen3-Reranker that classifies (query, document)
    pairs into one of three labels: `support`, `neutral`, or `against`.

    Example
    -------
    >>> reranker = ClinicalEvidenceReranker(device='cpu')      # <= CPU by default
    >>> queries   = ["Chlorthalidone does NOT cause hypokalaemia"]
    >>> docs      = ["Chlorthalidone often leads to low potassium."]
    >>> scores    = reranker.compute_scores(list(zip(queries, docs)))
    >>> print(scores)      # [[P(support), P(neutral), P(against)]]
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-Reranker-0.6B",
        max_length: int = 4096,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,   # fp32 is safe on CPU
    ) -> None:

        self.device      = torch.device(device)
        self.max_length  = max_length
        self.tokenizer   = AutoTokenizer.from_pretrained(
            model_name_or_path, padding_side="left", trust_remote_code=True
        )
        self.model       = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(self.device).eval()

        # --- verbalizer tokens ------------------------------------------------
        self.label_token_ids = {
            "support"  : self.tokenizer.convert_tokens_to_ids("support"),
            "against"   : self.tokenizer.convert_tokens_to_ids("against"),
            "neutral"   : self.tokenizer.convert_tokens_to_ids("neutral"),
            
        }

        # --- prompt template --------------------------------------------------
        self.prefix = (
            "<|im_start|>system\n"
            "Evaluate whether the provided Document (abstract) contains relevant clinical evidence, guidelines, "
            "or context with respect to the clinical claim made in the Query. "
            "Reply only with:\n"
            "support   – the document provides evidence that support or is consistent with the claim\n"
            "against    – the document actively refutes or conflicts with the claim\n"
            "neutral    – the document is unrelated to the claim or it is irrelevant to the query\n"
            
            "<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        self.prefix_tokens = self.tokenizer.encode(self.prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)

        # --- default retrieval instruction -----------------------------------
        self.default_instruction = (
            "Given a clinical query, retrieve relevant abstracts that provide evidence supporting the use of "
            "the indicated drug or therapeutic strategy for the specified clinical condition. "
            "Relevant abstracts may include clinical efficacy, dosing, safety, guidelines, mechanistic rationale, "
            "or data explicitly supporting the claim."
        )

    # --------------------------------------------------------------------- #
    #                          Public API                                   #
    # --------------------------------------------------------------------- #
    @torch.no_grad()
    def compute_scores(
        self,
        pairs: List[Tuple[str, str]],
        instruction: str | None = None,
        batch_size: int = 10,
    ) -> List[List[float]]:
        """
        Parameters
        ----------
        pairs : list of (query, document)
        instruction : optional custom instruction (if None, uses default)
        batch_size : number of pairs per batch

        Returns
        -------
        List[List[float]] with shape (len(pairs), 3) in the order:
        [support, neutral, against]
        """
        all_probs = []
        instr = instruction or self.default_instruction
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            encoded = self._prepare_batch(batch, instr)
            logits  = self.model(**encoded).logits[:, -1, :]  # (batch, vocab)
            logit_vec = torch.stack(
                [
                    logits[:, self.label_token_ids["support"]],
                    logits[:, self.label_token_ids["against"]],
                    logits[:, self.label_token_ids["neutral"]],
                ],
                dim=1,
            )
            probs = torch.softmax(logit_vec, dim=1).cpu().tolist()
            all_probs.extend(probs)
        return all_probs

    # --------------------------------------------------------------------- #
    #                       Convenience helpers                             #
    # --------------------------------------------------------------------- #
    def _format_prompt(self, instr: str, query: str, doc: str) -> str:
        return (
            f"<Instruct>: {instr.strip()}\n"
            f"<Query>: {query.strip()}\n"
            f"<Document>: {doc.strip()}"
        )

    def _prepare_batch(self, pairs: List[Tuple[str, str]], instruction: str):
        # 1) build the raw prompt strings
        prompts = [self._format_prompt(instruction, q, d) for q, d in pairs]

        # 2) tokenize (space reserved for prefix/suffix)
        enc = self.tokenizer(
            prompts,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )

        # 3) graft prefix/suffix and pad
        for i, ids in enumerate(enc["input_ids"]):
            enc["input_ids"][i] = self.prefix_tokens + ids + self.suffix_tokens

        enc = self.tokenizer.pad(enc, padding=True, return_tensors="pt", max_length=self.max_length)
        return {k: v.to(self.device) for k, v in enc.items()}

# ------------------------------------------------------------------------- #
#                               Demo                                        #
# ------------------------------------------------------------------------- #
if __name__ == "__main__":
    reranker = ClinicalEvidenceReranker(device="cpu")   # <- stays on CPU
    queries = [
            "Chlorthalidone is as an alternative to hydrochlorothiazide in hypertension. Chlorthalidone treatment does not trigger hypokalemia.",

    ]
    documents = [
    # Hypertension-related documents
    "Chlorthalidone is effective for treating hypertension, particularly in patients who have experienced hypokalemia from hydrochlorothiazide therapy.",
    "Hydrochlorothiazide is a commonly prescribed diuretic but can sometimes lead to low potassium levels.",
    "Chlorthalidone is an alternative to hydrochlorothiazide to treat hypertension. It decreases the risk of hypokalemia.",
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
    scores = reranker.compute_scores(list(zip(queries * len(documents), documents)))

    labels = ['support', 'against', 'neutral']
    for doc, p in zip(documents, scores):
        pred = labels[int(max(range(3), key=lambda i: p[i]))]
        print(f"{doc}\n  support={p[0]:.2%}  against={p[1]:.2%}  neutral={p[2]:.2%}  →  {pred}\n")
