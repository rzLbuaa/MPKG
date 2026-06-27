"""Small ranking metrics used by the synthetic workflow scripts."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return len(retrieved & relevant) / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    for index, item_id in enumerate(ranked_ids, start=1):
        if item_id in relevant:
            return 1.0 / index
    return 0.0


def dcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10) -> float:
    relevant = set(relevant_ids)
    score = 0.0
    for index, item_id in enumerate(ranked_ids[:k], start=1):
        gain = 1.0 if item_id in relevant else 0.0
        score += gain / math.log2(index + 1)
    return score


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int = 10) -> float:
    relevant = list(set(relevant_ids))
    if not relevant:
        return 0.0
    ideal_len = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_len + 1))
    if ideal == 0:
        return 0.0
    return dcg_at_k(ranked_ids, relevant, k=k) / ideal
