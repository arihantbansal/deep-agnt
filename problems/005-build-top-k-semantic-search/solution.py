import numpy as np


def top_k_search(query, documents, k):
    """Return the k most similar documents as [(index, score), ...], best first."""
    
    scores = cosine_similarity(query, documents)
    
    enumerated_scores = [(i, score) for i, score in enumerate(scores)]

    enumerated_scores.sort(key=lambda x: x[1], reverse=True)

    return enumerated_scores[:k]
