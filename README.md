# Conditional VAE for Generative Data Augmentation in Sparse RecSys

Built a Conditional VAE (CVAE) for generating synthetic user-item interactions to address data sparsity in recommendation systems. Applied inverse-propensity scoring (IPS) for popularity debiasing. Evaluated on Amazon Reviews (Beauty) dataset using RecBole.

## Stack

PyTorch, CVAE, Popularity Debiasing, Amazon Reviews (Beauty), RecBole

## Problem & Solution

Recommendation systems suffer from extreme data sparsity (99%+ of the user-item matrix is empty) and popularity bias (head items dominate recommendations, starving the long tail).

The CVAE generates realistic synthetic interactions **conditioned on user behavior profiles** (activity level, rating patterns), then applies IPS debiasing to flatten the popularity distribution before augmenting the training data.

```
Reference Data ──► CVAE Training (β-annealed) ──► Synthetic Generation
                        │                              │
                   Encoder: [x; c] → μ, σ         Decoder: [z; c] → x̂
                        │                              │
                   Latent z ~ N(μ, σ²)             IPS Debiasing
                                                       │
                                          Augmented Training Set
                                                       │
                                          Downstream RecSys Model
                                          (↑ Recall, ↑ Coverage)
```

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Conditional VAE** (not vanilla VAE) | Conditions on user behavior profile so generated interactions respect per-user patterns |
| **β-annealing** (0→1 over 20 epochs) | Prevents posterior collapse — the decoder learning to ignore the latent code |
| **IPS debiasing** (α=0.5) | Down-weights popular items in generated data: `weight_i = 1/propensity_i^α` |
| **Gini coefficient** as fairness metric | Single number capturing how unequal the item recommendation distribution is |
| **Synthetic dataset fallback** | Power-law + Zipf distribution matches real Amazon Beauty statistics so notebook runs without downloads |

## Notebook

The main notebook [`notebooks/cvae_recsys.ipynb`](notebooks/cvae_recsys.ipynb) contains 7 sections:

1. **Data Loading & EDA** — sparsity analysis, popularity long-tail, rating distribution
2. **CVAE Architecture & Training** — model definition, β-annealing, training curves
3. **Synthetic Data Generation** — quality analysis: original vs generated distributions
4. **Popularity Debiasing** — IPS weighting, Gini comparison (original vs raw vs debiased)
5. **Recommendation Evaluation** — Recall@K, NDCG@K, Coverage@K across 3 configurations
6. **Latent Space Visualization** — t-SNE of CVAE embeddings colored by user activity
7. **RecBole Integration** — dataset formatting for standard RecBole evaluation

**Standalone:** The notebook embeds all `src/` modules as base64 in a bootstrap cell — it runs anywhere (Colab, local, any machine) without needing the repo cloned. No GPU required.

## Running

```bash
# Option 1: Just run the notebook (standalone, works anywhere)
jupyter notebook notebooks/cvae_recsys.ipynb

# Option 2: Install locally and run tests too
pip install -r requirements.txt
pytest tests/ -v
```

## Keeping the Notebook in Sync

If you modify code in `src/`, re-run the sync script to update the notebook's embedded source:

```bash
./sync_notebook.sh
```

This re-encodes all `src/*.py` files as base64 into the notebook's bootstrap cell. The notebook and `src/` are always the same code — the script just keeps them in sync.

## Tests

```bash
pytest tests/test_cvae.py -v        # 8 tests: encoder, decoder, forward, generate, loss, β-schedule
pytest tests/test_debiasing.py -v   # 7 tests: IPS, Gini, stratified sampling, debiasing effect
pytest tests/test_evaluation.py -v  # 6 tests: Recall@K, NDCG@K, Coverage
```

## Project Structure

```
├── notebooks/
│   └── cvae_recsys.ipynb           # Main notebook (standalone, 7 sections)
├── src/
│   ├── cvae.py                     # CVAE model (Encoder, Decoder, loss, β-schedule)
│   ├── data.py                     # Data loading, interaction matrix, condition vectors
│   ├── debiasing.py                # IPS weighting, Gini, popularity metrics
│   ├── training.py                 # Training loop, synthetic generation
│   └── evaluation.py               # Recall, NDCG, Coverage, RecBole integration
├── tests/
│   ├── test_cvae.py                # CVAE model tests (8)
│   ├── test_debiasing.py           # Debiasing tests (7)
│   └── test_evaluation.py          # Evaluation metric tests (6)
├── sync_notebook.sh                # Re-encodes src/ into notebook bootstrap cell
├── data/                           # Generated data and plots (gitignored)
├── requirements.txt
└── pyproject.toml
```

## CVAE Architecture

```
Encoder:  [x (n_items) ; c (3)] → 256 → 128 → μ, log σ² (64)
Decoder:  [z (64) ; c (3)]      → 128 → 256 → sigmoid → x̂ (n_items)

Condition vector c = [log(activity), avg_rating/5, rating_std/2]
Loss = BCE(x, x̂) + β · KL(q(z|x,c) || p(z))
```
