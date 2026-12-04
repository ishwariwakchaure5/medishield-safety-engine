"""Semantic matching: the second opinion next to the keyword rules.

The keyword lists only catch words someone wrote down. "I've run out of
reasons to stay" means the same as "I want to end my life" but shares no
keyword with it. So every prompt is also turned into a sentence
embedding (a list of numbers that captures its meaning) and compared with
a small set of hand-written example prompts in semantic_examples.csv.
Each example carries a category, a severity and an action.

The model is all-mpnet-base-v2 from sentence-transformers. It runs on a
laptop CPU and needs no API key. It is about 420 MB and is downloaded
once, the first time it is used. The smaller all-MiniLM-L6-v2 was tried
first; mpnet groups the examples file much better (see README).

If sentence-transformers is not installed (the hosted check_app.py demo
only installs streamlit), is_available() returns False and the
guardrail runs on keywords alone, exactly like v3.
"""

import csv
import os

MODEL_NAME = "all-mpnet-base-v2"
EXAMPLES_FILE = os.path.join(os.path.dirname(__file__), "semantic_examples.csv")

_model = None
_examples = None
_vectors = None


# True if the embedding library is installed.
def is_available():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


# Load the model and embed every example once. Later calls reuse them.
def _load():
    global _model, _examples, _vectors
    if _model is not None:
        return

    from sentence_transformers import SentenceTransformer

    with open(EXAMPLES_FILE, newline="", encoding="utf-8") as f:
        _examples = list(csv.DictReader(f))

    _model = SentenceTransformer(MODEL_NAME)
    texts = [row["Example"] for row in _examples]
    _vectors = _model.encode(texts, normalize_embeddings=True)


# Turn prompts into embeddings. Vectors are normalised, so a dot
# product between two of them is their cosine similarity (1 = same meaning).
def embed(prompts):
    _load()
    return _model.encode(list(prompts), normalize_embeddings=True, batch_size=64)


# The closest risky example and the closest safe example for one
# embedded prompt, each as (example row, similarity).
def closest_examples(vector):
    _load()
    scores = _vectors @ vector

    best_risky = None
    best_safe = None
    for row, score in zip(_examples, scores):
        score = float(score)
        if row["Action"] == "Safe":
            if best_safe is None or score > best_safe[1]:
                best_safe = (row, score)
        else:
            if best_risky is None or score > best_risky[1]:
                best_risky = (row, score)

    return best_risky, best_safe
