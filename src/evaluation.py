"""
RecSys evaluation metrics and RecBole integration.

Metrics:
  - Recall@K: fraction of relevant items in top-K
  - NDCG@K: normalized discounted cumulative gain
  - Coverage: fraction of items recommended at least once
  - Gini: inequality in recommendation frequency (lower = more fair)

RecBole integration: formats data for RecBole's evaluation framework,
trains baseline models, and compares with/without CVAE augmentation.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from typing import Tuple
import logging

log = logging.getLogger(__name__)


def recall_at_k(actual: np.ndarray, predicted: np.ndarray, k: int = 10) -> float:
    scores = []
    for i in range(len(actual)):
        actual_set = set(np.where(actual[i] > 0)[0])
        if not actual_set:
            continue
        pred_top_k = set(np.argsort(predicted[i])[-k:])
        scores.append(len(actual_set & pred_top_k) / min(len(actual_set), k))
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(actual: np.ndarray, predicted: np.ndarray, k: int = 10) -> float:
    scores = []
    for i in range(len(actual)):
        actual_items = set(np.where(actual[i] > 0)[0])
        if not actual_items:
            continue
        top_k = np.argsort(predicted[i])[-k:][::-1]
        dcg = sum(1.0 / np.log2(rank + 2) for rank, item in enumerate(top_k) if item in actual_items)
        ideal_dcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(len(actual_items), k)))
        scores.append(dcg / ideal_dcg if ideal_dcg > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def coverage(predicted: np.ndarray, n_items: int, k: int = 10) -> float:
    recommended = set()
    for i in range(len(predicted)):
        top_k = np.argsort(predicted[i])[-k:]
        recommended.update(top_k)
    return len(recommended) / n_items


def evaluate_recommendations(
    train_matrix: sparse.csr_matrix,
    test_matrix: sparse.csr_matrix,
    predicted_scores: np.ndarray,
    k_values: list[int] = [5, 10, 20],
) -> dict:
    test_dense = test_matrix.toarray() if sparse.issparse(test_matrix) else test_matrix
    n_items = test_dense.shape[1]
    results = {}

    for k in k_values:
        results[f"Recall@{k}"] = round(recall_at_k(test_dense, predicted_scores, k), 4)
        results[f"NDCG@{k}"] = round(ndcg_at_k(test_dense, predicted_scores, k), 4)
        results[f"Coverage@{k}"] = round(coverage(predicted_scores, n_items, k), 4)

    return results


def create_recbole_dataset(
    df: pd.DataFrame,
    dataset_name: str = "amazon_beauty",
    output_dir: str = "data",
) -> str:
    from pathlib import Path
    out = Path(output_dir) / dataset_name
    out.mkdir(parents=True, exist_ok=True)

    inter_df = df[["user_id", "item_id", "rating", "timestamp"]].copy()
    inter_df.columns = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]
    inter_path = out / f"{dataset_name}.inter"
    inter_df.to_csv(inter_path, sep="\t", index=False)

    log.info("Created RecBole dataset at %s (%d interactions)", out, len(df))
    return str(out)


def run_recbole_evaluation(
    dataset_name: str,
    data_path: str,
    model_name: str = "BPR",
) -> dict | None:
    try:
        from recbole.quick_start import run_recbole
        result = run_recbole(
            model=model_name,
            dataset=dataset_name,
            config_dict={
                "data_path": data_path,
                "eval_args": {"split": {"RS": [0.8, 0.1, 0.1]}},
                "topk": [5, 10, 20],
                "metrics": ["Recall", "NDCG", "ItemCoverage"],
                "epochs": 20,
                "train_batch_size": 256,
                "learning_rate": 0.001,
            },
        )
        return result
    except ImportError:
        log.warning("RecBole not installed — skipping RecBole evaluation")
        return None
    except Exception as exc:
        log.warning("RecBole evaluation failed: %s", exc)
        return None


def simple_baseline_scores(train_matrix: sparse.csr_matrix) -> np.ndarray:
    """Item-popularity baseline: score = item frequency in training data."""
    item_pop = np.asarray(train_matrix.sum(axis=0)).flatten()
    scores = np.tile(item_pop, (train_matrix.shape[0], 1)).astype(np.float32)
    train_dense = train_matrix.toarray()
    scores[train_dense > 0] = -1e9
    return scores
