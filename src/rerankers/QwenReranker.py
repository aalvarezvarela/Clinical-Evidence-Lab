# ---------------------------------------------------------------------------
# Qwen LLM-based cross-encoder ‒ turnkey wrapper
# ---------------------------------------------------------------------------
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class QwenReranker:
    """
    Thin convenience wrapper around the open-weight Qwen-Reranker models.
    Usage
    -----
        reranker = QwenReranker("Qwen/Qwen3-Reranker-0.6B", device=DEVICE)  # instantiate once
        scores   = reranker.score(query, docs)                            # any time you need scores
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Reranker-0.6B", device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", trust_remote_code=True)
        self.model     = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).eval().to(device)

        # id for the two terminal tokens the model uses to decide "yes" / "no"
        self.id_yes   = self.tokenizer.convert_tokens_to_ids("yes")
        self.id_no    = self.tokenizer.convert_tokens_to_ids("no")

        # static prompt parts ------------------------------------------------
        self.max_len = 8192
        self.prefix  = (
            "<|im_start|>system\nEvaluate whether the provided Document (abstract) contains relevant clinical evidence, "
            "guidelines, or context that supports the clinical claim made in the Query. Relevant information includes "
            "clinical efficacy outcomes, dosage recommendations, safety considerations, mechanistic explanations, or "
            "regional guidelines. Answer strictly with \"yes\" if the Document supports the claim in the Query, and "
            "\"no\" if it is against, contradicts or is unrelated to the claim.<|im_end|>\n"
            "<|im_start|>user\n"
        )
        self.suffix  = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_ids = self.tokenizer.encode(self.prefix,  add_special_tokens=False)
        self.suffix_ids = self.tokenizer.encode(self.suffix,  add_special_tokens=False)

    # ---------- helper ------------------------------------------------------
    @staticmethod
    def _instruction_text(query: str, doc: str) -> str:
        instruction = (
            "Given a clinical query, retrieve relevant abstracts that provide evidence supporting the use of "
            "the indicated drug or therapeutic strategy for the specified clinical condition. Relevant abstracts "
            "supporting the claims may include information about clinical efficacy, recommended dosing, safety considerations, "
            "mechanistic explanations, guidelines, clinical evidence regarding therapeutic substitutions if "
            "mentioned in the query, or data explicitly supporting the clinical claim made in the query."
        )
        return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"

    def _prepare_inputs(self, pairs):
        """
        Tokenise, left-pad, and add the system/user/assistant wrappers so the
        model sees exactly the pattern it was trained on.
        """
        toks = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_len - len(self.prefix_ids) - len(self.suffix_ids),
        )
        # prepend / append wrapper tokens
        for i, ids in enumerate(toks["input_ids"]):
            toks["input_ids"][i] = self.prefix_ids + ids + self.suffix_ids
        toks = self.tokenizer.pad(toks, padding=True, return_tensors="pt", max_length=self.max_len)
        toks = {k: v.to(self.model.device) for k, v in toks.items()}
        return toks

    @torch.no_grad()
    def _logit_to_score(self, inputs):
        """
        Convert model logits to a scalar probability in [0,1] that the doc
        supports the query (higher = better).
        """
        logits      = self.model(**inputs).logits[:, -1, :]          # final-token logits
        logit_yes   = logits[:, self.id_yes]
        logit_no    = logits[:, self.id_no]
        both        = torch.stack([logit_no, logit_yes], dim=1)
        probs       = torch.nn.functional.log_softmax(both, dim=1)[:, 1].exp()
        return probs.cpu().tolist()

    # ---------- public API ---------------------------------------------------
    def score(self, query: str, docs: list[str]) -> list[float]:
        """
        Parameters
        ----------
        query : str
        docs  : List[str] ‒ each element can be abstract only, title+abstract,
                           or any other text you want scored.

        Returns
        -------
        List[float] ‒ length == len(docs); higher = more relevant
        """
        pairs  = [self._instruction_text(query, d) for d in docs]
        inputs = self._prepare_inputs(pairs)
        return self._logit_to_score(inputs)
