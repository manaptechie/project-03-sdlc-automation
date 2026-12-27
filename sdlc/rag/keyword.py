"""Small, inspectable BM25 scorer built from committed chunks; no second persistence layer."""
import math
import re
from collections import Counter

_STOP = set("a an the is are be to of and or in on for with as by it that this shall must should can".split())


def terms(text):
    return [word for word in re.findall(r"[\w]+(?:[-.][\w]+)*", text.casefold()) if word not in _STOP]


class BM25Index:
    def __init__(self, texts):
        self.documents = [Counter(terms(text)) for text in texts]

    def scores(self, query, indices=None, k1=1.5, b=0.75):
        documents = self.documents if indices is None else [self.documents[i] for i in indices]
        return _scores(query, documents, k1, b)


def _scores(query, documents, k1, b):
    n = len(documents)
    lengths = [sum(doc.values()) for doc in documents]
    average = sum(lengths) / n if n else 1
    scores = [0.0] * n
    for term in set(terms(query)):
        frequency = sum(term in doc for doc in documents)
        if not frequency:
            continue
        idf = math.log(1 + (n - frequency + 0.5) / (frequency + 0.5))
        for i, doc in enumerate(documents):
            tf = doc.get(term, 0)
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / max(average, 1)))
    return scores


def bm25_scores(query, texts, k1=1.5, b=0.75):
    return BM25Index(texts).scores(query, k1=k1, b=b)
