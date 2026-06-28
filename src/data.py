"""
Data loading and preprocessing for Amazon Reviews (Beauty).

If the dataset isn't available locally, generates a synthetic dataset
with similar statistical properties (power-law item popularity, sparse
user-item interactions) so the notebook runs end-to-end without downloads.

Outputs:
  - User-item interaction matrix (sparse binary)
  - Condition vectors (user activity level, item avg rating)
  - Train/val/test splits (leave-one-out by timestamp)
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Tuple
import logging

log = logging.getLogger(__name__)


def load_amazon_beauty(data_dir: str = "data") -> pd.DataFrame:
    path = Path(data_dir) / "Amazon_Beauty.inter"
    if path.exists():
        log.info("Loading Amazon Beauty from %s", path)
        df = pd.read_csv(path, sep="\t")
        df.columns = [c.split(":")[0] for c in df.columns]
        return df

    log.info("Amazon Beauty dataset not found — generating synthetic dataset")
    return generate_synthetic_dataset()


def generate_synthetic_dataset(
    n_users: int = 2000,
    n_items: int = 1500,
    n_interactions: int = 20000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    item_popularity = rng.zipf(1.5, n_items).astype(float)
    item_popularity /= item_popularity.sum()

    user_activity = rng.exponential(1.0, n_users)
    user_activity /= user_activity.sum()

    users, items, ratings, timestamps = [], [], [], []
    base_ts = 1400000000

    for _ in range(n_interactions):
        u = rng.choice(n_users, p=user_activity)
        i = rng.choice(n_items, p=item_popularity)
        r = rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.20, 0.35, 0.30])
        t = base_ts + rng.randint(0, 365 * 24 * 3600)
        users.append(u)
        items.append(i)
        ratings.append(r)
        timestamps.append(t)

    df = pd.DataFrame({
        "user_id": users,
        "item_id": items,
        "rating": ratings,
        "timestamp": timestamps,
    })
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    df = df.sort_values("timestamp").reset_index(drop=True)

    log.info("Generated synthetic dataset: %d interactions, %d users, %d items",
             len(df), df["user_id"].nunique(), df["item_id"].nunique())
    return df


def build_interaction_matrix(df: pd.DataFrame) -> Tuple[sparse.csr_matrix, dict, dict]:
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())
    user_map = {uid: idx for idx, uid in enumerate(user_ids)}
    item_map = {iid: idx for idx, iid in enumerate(item_ids)}

    rows = df["user_id"].map(user_map).values
    cols = df["item_id"].map(item_map).values
    data = np.ones(len(df), dtype=np.float32)

    matrix = sparse.csr_matrix((data, (rows, cols)),
                                shape=(len(user_ids), len(item_ids)))
    matrix.data[:] = 1.0
    return matrix, user_map, item_map


def build_condition_vectors(df: pd.DataFrame, user_map: dict, item_map: dict,
                             n_items: int) -> np.ndarray:
    n_users = len(user_map)
    conditions = np.zeros((n_users, 3), dtype=np.float32)

    user_stats = df.groupby("user_id").agg(
        n_interactions=("item_id", "count"),
        avg_rating=("rating", "mean"),
        rating_std=("rating", "std"),
    ).fillna(0)

    for uid, idx in user_map.items():
        if uid in user_stats.index:
            row = user_stats.loc[uid]
            conditions[idx, 0] = np.log1p(row["n_interactions"])
            conditions[idx, 1] = row["avg_rating"] / 5.0
            conditions[idx, 2] = row["rating_std"] / 2.0

    # Normalize
    for col in range(conditions.shape[1]):
        col_max = conditions[:, col].max()
        if col_max > 0:
            conditions[:, col] /= col_max

    return conditions


def leave_one_out_split(df: pd.DataFrame, seed: int = 42
                         ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["user_id", "timestamp"])

    test_rows = df.groupby("user_id").tail(1)
    remaining = df.drop(test_rows.index)
    val_rows = remaining.groupby("user_id").tail(1)
    train_rows = remaining.drop(val_rows.index)

    # Filter users with at least 1 training interaction
    valid_users = train_rows["user_id"].unique()
    train_rows = train_rows[train_rows["user_id"].isin(valid_users)]
    val_rows = val_rows[val_rows["user_id"].isin(valid_users)]
    test_rows = test_rows[test_rows["user_id"].isin(valid_users)]

    return train_rows, val_rows, test_rows


def compute_item_popularity(df: pd.DataFrame) -> pd.Series:
    return df["item_id"].value_counts()


def sparsity(matrix: sparse.csr_matrix) -> float:
    return 1.0 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])
