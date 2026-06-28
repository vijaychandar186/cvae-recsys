"""Evaluation metrics tests."""

import pytest
import numpy as np
from src.evaluation import recall_at_k, ndcg_at_k, coverage


def test_recall_perfect():
    actual = np.array([[1, 0, 0, 1, 0]])
    predicted = np.array([[0.9, 0.1, 0.2, 0.8, 0.3]])
    assert recall_at_k(actual, predicted, k=2) == 1.0


def test_recall_zero():
    actual = np.array([[1, 0, 0, 0, 0]])
    predicted = np.array([[0.1, 0.9, 0.8, 0.7, 0.6]])
    assert recall_at_k(actual, predicted, k=2) == 0.0


def test_ndcg_perfect():
    actual = np.array([[1, 0, 0, 0, 0]])
    predicted = np.array([[1.0, 0.1, 0.2, 0.3, 0.4]])
    assert ndcg_at_k(actual, predicted, k=5) == 1.0


def test_ndcg_range():
    actual = np.array([[1, 0, 1, 0, 1]])
    predicted = np.array([[0.5, 0.8, 0.3, 0.9, 0.1]])
    score = ndcg_at_k(actual, predicted, k=5)
    assert 0 <= score <= 1


def test_coverage():
    predicted = np.array([
        [0.9, 0.1, 0.2, 0.3, 0.4],
        [0.1, 0.9, 0.2, 0.3, 0.4],
    ])
    cov = coverage(predicted, n_items=5, k=2)
    assert 0 < cov <= 1.0


def test_coverage_full():
    predicted = np.eye(5)
    cov = coverage(predicted, n_items=5, k=1)
    assert cov == 1.0
