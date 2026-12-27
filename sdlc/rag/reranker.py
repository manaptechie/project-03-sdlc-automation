"""Optional local cross-encoder. Failures are explicit; never cache a fallback ranking."""
import inspect

import numpy as np


class CrossEncoderReranker:
    def __init__(self, model):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise ValueError("Install sentence-transformers before enabling cross-encoder reranking") from error
        from torch import nn
        parameter = "activation_fn" if "activation_fn" in inspect.signature(CrossEncoder).parameters else "default_activation_function"
        self.model = CrossEncoder(model, **{parameter: nn.Identity()})

    def score(self, query, chunks):
        scores = np.asarray(self.model.predict([(query, c.text) for c in chunks]), dtype="float64").reshape(-1)
        if len(scores) != len(chunks) or not np.isfinite(scores).all():
            raise ValueError("Reranker returned invalid scores")
        return (1 / (1 + np.exp(-np.clip(scores, -60, 60)))).tolist()
