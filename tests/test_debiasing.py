"""Debiasing tests — pure numpy, no external data."""

import pytest
import numpy as np
from scipy import sparse
from src.debiasing import (
    compute_propensity_scores, ips_weights, debias_generated_interactions,
    gini_coefficient, popularity_metrics, popularity_stratified_sample,
)


def _make_biased_matrix():
    rng = np.random.RandomState(42)
    rows, cols, data = [], [], []
    for u in range(100):
        n_items = rng.randint(1, 10)
        item_probs = np.array([1.0 / (i + 1) for i in range(50)])
        item_probs /= item_probs.sum()
        items = rng.choice(50, size=n_items, replace=False, p=item_probs)
        for i in items:
            rows.append(u)
            cols.append(i)
            data.append(1.0)
    return sparse.csr_matrix((data, (rows, cols)), shape=(100, 50))


def test_propensity_scores_range():
    mat = _make_biased_matrix()
    prop = compute_propensity_scores(mat, alpha=0.5)
    assert prop.min() > 0
    assert prop.max() <= 1.0
    assert len(prop) == 50


def test_ips_weights_inverse_relation():
    mat = _make_biased_matrix()
    weights = ips_weights(mat, alpha=0.5)
    item_counts = np.asarray(mat.sum(axis=0)).flatten()
    most_popular = np.argmax(item_counts)
    least_popular_nonzero = np.argmin(item_counts[item_counts > 0])
    assert weights[most_popular] < weights.max()


def test_debias_reduces_popular_item_prob():
    rng = np.random.RandomState(42)
    probs = rng.rand(10, 50)
    probs /= probs.sum(axis=1, keepdims=True)
    item_pop = np.array([100 - i for i in range(50)], dtype=float)

    debiased = debias_generated_interactions(probs, item_pop, alpha=0.5)
    assert debiased.shape == probs.shape
    assert np.allclose(debiased.sum(axis=1), 1.0, atol=1e-5)

    original_top_mean = probs[:, :5].mean()
    debiased_top_mean = debiased[:, :5].mean()
    assert debiased_top_mean < original_top_mean


def test_gini_perfect_equality():
    counts = np.ones(100)
    assert abs(gini_coefficient(counts)) < 0.02


def test_gini_high_inequality():
    counts = np.zeros(100)
    counts[0] = 1000
    g = gini_coefficient(counts)
    assert g > 0.9


def test_popularity_metrics():
    counts = np.array([100, 50, 25, 10, 5, 2, 1, 1, 1, 1])
    m = popularity_metrics(counts)
    assert "gini" in m
    assert "tail_ratio" in m
    assert "head_20pct_concentration" in m
    assert 0 <= m["gini"] <= 1
    assert m["head_20pct_concentration"] > 0.5


def test_stratified_sampling_boosts_tail():
    rng = np.random.RandomState(42)
    probs = np.ones((5, 20)) / 20
    item_pop = np.array([100] * 5 + [1] * 15, dtype=float)
    sampled = popularity_stratified_sample(probs, item_pop, k=10, tail_boost=5.0)
    assert sampled.shape == (5, 10)
    tail_items = sampled >= 5
    assert tail_items.mean() > 0.5
