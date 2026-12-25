"""Offline pair sets and dual-ranking consistency objective."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


PairSets = List[List[Tuple[int, int]]]


def build_pair_sets(pi_list: Sequence[Sequence[int]], C: int,
                    M: int = 10) -> PairSets:
    if len(pi_list) != C or M <= 0:
        raise ValueError("Expected one canonical permutation per class and M > 0")
    result: PairSets = []
    for c, ranking in enumerate(pi_list):
        order = [int(v) for v in ranking]
        if len(order) != C or sorted(order) != list(range(C)):
            raise ValueError("pi_list[%d] must be a permutation of class indices" % c)
        front, back = order[:M], order[-M:]
        rank_position = {class_id: pos for pos, class_id in enumerate(order)}
        pairs = [(i, j) for i in front for j in back
                 if i != c and j != c and rank_position[i] < rank_position[j]]
        result.append(pairs)
    return result


def dual_ranking_consistency_loss(D: torch.Tensor, pair_sets: PairSets,
                                 m: float = 0.2,
                                 reduction: str = "mean") -> torch.Tensor:
    if D.ndim != 2 or D.shape[0] != D.shape[1] or len(pair_sets) != D.shape[0]:
        raise ValueError("D must be square and have one pair set per class")
    if reduction not in ("mean", "sum"):
        raise ValueError("reduction must be 'mean' or 'sum'")
    terms = [F.relu(D[c, j] - D[c, i] + m)
             for c, pairs in enumerate(pair_sets) for i, j in pairs]
    if not terms:
        return D.new_zeros(())
    values = torch.stack(terms)
    return values.mean() if reduction == "mean" else values.sum()
