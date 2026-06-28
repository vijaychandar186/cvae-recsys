"""
Popularity debiasing for CVAE-generated synthetic interactions.

Problem: recommender systems exhibit popularity bias — popular items get
recommended disproportionately, creating a feedback loop. When a CVAE is
trained on biased data, it reproduces (and amplifies) this bias in generated
synthetic interactions.

Solution: apply inverse-propensity scoring (IPS) to down-weight popular items
during both training and generation, producing synthetic data with a more
uniform item distribution.

Methods:
  1. IPS weighting: weight_i = 1 / popularity_i^α
  2. Popularity-stratified sampling: oversample tail items in generated data
  3. Calibrated generation: post-hoc re-rank generated interactions to match
     a target popularity distribution
"""

import numpy as np
import pandas as pd
from scipy import sparse
from typing import Tuple


def compute_propensity_scores(
    interaction_matrix: sparse.csr_matrix,
    alpha: float = 0.5,
) -> np.ndarray:
    item_counts = np.asarray(interaction_matrix.sum(axis=0)).flatten()
    max_count = item_counts.max()
    propensity = (item_counts / max_count) ** alpha
    propensity = np.clip(propensity, 1e-6, 1.0)
    return propensity


def ips_weights(
    interaction_matrix: sparse.csr_matrix,
    alpha: float = 0.5,
) -> np.ndarray:
    propensity = compute_propensity_scores(interaction_matrix, alpha)
    weights = 1.0 / propensity
    weights /= weights.mean()
    return weights


def apply_ips_to_matrix(
    interaction_matrix: sparse.csr_matrix,
    alpha: float = 0.5,
) -> sparse.csr_matrix:
    weights = ips_weights(interaction_matrix, alpha)
    weighted = interaction_matrix.copy().astype(np.float32)
    weighted = weighted.multiply(weights[np.newaxis, :])
    return weighted


def debias_generated_interactions(
    generated_probs: np.ndarray,
    item_popularity: np.ndarray,
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> np.ndarray:
    max_pop = item_popularity.max()
    propensity = (item_popularity / max_pop) ** alpha
    propensity = np.clip(propensity, 1e-6, 1.0)

    debiased = generated_probs / (propensity ** temperature)
    row_sums = debiased.sum(axis=1, keepdims=True)
    row_sums = np.clip(row_sums, 1e-8, None)
    debiased /= row_sums
    return debiased


def popularity_stratified_sample(
    generated_probs: np.ndarray,
    item_popularity: np.ndarray,
    k: int = 10,
    tail_boost: float = 2.0,
) -> np.ndarray:
    n_users, n_items = generated_probs.shape
    median_pop = np.median(item_popularity)

    sampled = np.zeros((n_users, k), dtype=np.int64)
    for u in range(n_users):
        probs = generated_probs[u].copy()
        tail_mask = item_popularity < median_pop
        probs[tail_mask] *= tail_boost
        probs /= probs.sum()
        sampled[u] = np.random.choice(n_items, size=k, replace=False, p=probs)

    return sampled


def gini_coefficient(counts: np.ndarray) -> float:
    sorted_counts = np.sort(counts).astype(float)
    n = len(sorted_counts)
    if n == 0 or sorted_counts.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * sorted_counts) / (n * sorted_counts.sum())) - (n + 1) / n)


def popularity_metrics(item_counts: np.ndarray) -> dict:
    total = item_counts.sum()
    if total == 0:
        return {"gini": 0.0, "tail_ratio": 0.0, "head_concentration": 0.0}

    sorted_counts = np.sort(item_counts)[::-1]
    n = len(sorted_counts)

    top_20_share = sorted_counts[:max(1, n // 5)].sum() / total
    tail_items = (item_counts > 0).sum()
    tail_ratio = tail_items / n if n > 0 else 0.0

    return {
        "gini": round(gini_coefficient(item_counts), 4),
        "tail_ratio": round(tail_ratio, 4),
        "head_20pct_concentration": round(top_20_share, 4),
    }
