"""Shared binary relevance metrics for full retrieval rankings."""


def average_precision(ids, relevant):
    if not relevant:
        return None
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate image in ranking")
    hits = 0
    total = 0.0
    for rank, image in enumerate(ids, 1):
        if image in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def reranked_ids(original, prefix):
    """Keep everything outside the verified prefix in original order."""
    if len(prefix) > len(original) or set(prefix) != set(original[:len(prefix)]):
        raise ValueError("Invalid reranked prefix")
    return prefix + original[len(prefix):]
