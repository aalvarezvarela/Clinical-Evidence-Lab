import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import Sequence

class CrossEncoderReranker:
    """Light wrapper around any HF cross-encoder that outputs a scalar score."""

    def __init__(
        self,
        model_name: str,
        device: str | torch.device = "cpu",
    ):
        self.device    = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        self.max_len = getattr(self.tokenizer, "model_max_length", 512)
        # print(f"Max length for {model.__class__.__name__}: {max_len}")
        if self.max_len is None or self.max_len > 1e5:  # Sometimes it's set to a huge placeholder
            self.max_len = 512
        # auto-detect the *right* dimension (handles regression / 2-class classifiers)
        with torch.no_grad():
            dummy = self.tokenizer("foo", "bar", return_tensors="pt").to(self.device)
            out   = self.model(**dummy)
            self._multi_class = out.logits.shape[-1] > 1   # e.g. [neg, pos]

    @torch.no_grad()
    def score(self, query: str, docs: Sequence[str]) -> np.ndarray:
        """Return a NumPy vector of shape (len(docs),)."""
        pairs     = [(query, d) for d in docs]
        encodings = self.tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            truncation=True,
            padding=True,
            return_tensors="pt",
            max_length=self.max_len,
        ).to(self.device)

        logits = self.model(**encodings).logits      # (batch, C) or (batch, 1)
        scores = logits[:, 1] if self._multi_class else logits.squeeze(-1)
        return scores.cpu().numpy()
    
