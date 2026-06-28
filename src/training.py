"""
CVAE training loop with β-annealing and optional IPS-weighted loss.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from scipy import sparse
from typing import Tuple
import logging

from src.cvae import CVAE, cvae_loss, beta_schedule
from src.debiasing import ips_weights

log = logging.getLogger(__name__)


def prepare_dataloaders(
    train_matrix: sparse.csr_matrix,
    conditions: np.ndarray,
    batch_size: int = 128,
    val_matrix: sparse.csr_matrix | None = None,
) -> Tuple[DataLoader, DataLoader | None]:
    X_train = torch.FloatTensor(train_matrix.toarray())
    C_train = torch.FloatTensor(conditions[:X_train.shape[0]])

    train_ds = TensorDataset(X_train, C_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if val_matrix is not None:
        X_val = torch.FloatTensor(val_matrix.toarray())
        C_val = torch.FloatTensor(conditions[:X_val.shape[0]])
        val_ds = TensorDataset(X_val, C_val)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def train_cvae(
    model: CVAE,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    n_epochs: int = 50,
    lr: float = 1e-3,
    anneal_epochs: int = 20,
    use_ips: bool = False,
    item_weights: np.ndarray | None = None,
    device: str = "cpu",
) -> dict:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    weight_tensor = None
    if use_ips and item_weights is not None:
        weight_tensor = torch.FloatTensor(item_weights).to(device)

    history = {"train_loss": [], "train_recon": [], "train_kl": [],
               "val_loss": [], "beta": []}

    for epoch in range(1, n_epochs + 1):
        model.train()
        beta = beta_schedule(epoch, anneal_epochs)
        epoch_loss, epoch_recon, epoch_kl, n_samples = 0, 0, 0, 0

        for x_batch, c_batch in train_loader:
            x_batch, c_batch = x_batch.to(device), c_batch.to(device)
            x_recon, mu, logvar = model(x_batch, c_batch)

            if weight_tensor is not None:
                x_weighted = x_batch * weight_tensor.unsqueeze(0)
                loss, recon, kl = cvae_loss(x_recon, x_weighted, mu, logvar, beta)
            else:
                loss, recon, kl = cvae_loss(x_recon, x_batch, mu, logvar, beta)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = x_batch.size(0)
            epoch_loss += loss.item()
            epoch_recon += recon.item()
            epoch_kl += kl.item()
            n_samples += bs

        history["train_loss"].append(epoch_loss / n_samples)
        history["train_recon"].append(epoch_recon / n_samples)
        history["train_kl"].append(epoch_kl / n_samples)
        history["beta"].append(beta)

        if val_loader is not None:
            val_loss = _evaluate(model, val_loader, beta, device)
            history["val_loss"].append(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            log.info("Epoch %3d/%d  loss=%.4f  recon=%.4f  kl=%.4f  β=%.3f",
                     epoch, n_epochs, history["train_loss"][-1],
                     history["train_recon"][-1], history["train_kl"][-1], beta)

    return history


def _evaluate(model: CVAE, loader: DataLoader, beta: float, device: str) -> float:
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for x_batch, c_batch in loader:
            x_batch, c_batch = x_batch.to(device), c_batch.to(device)
            x_recon, mu, logvar = model(x_batch, c_batch)
            loss, _, _ = cvae_loss(x_recon, x_batch, mu, logvar, beta)
            total_loss += loss.item()
            n += x_batch.size(0)
    return total_loss / n


def generate_synthetic_interactions(
    model: CVAE,
    conditions: np.ndarray,
    n_samples_per_user: int = 1,
    threshold: float = 0.5,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    model = model.to(device)
    all_generated = []

    c_tensor = torch.FloatTensor(conditions).to(device)
    for i in range(len(conditions)):
        c = c_tensor[i]
        generated = model.generate(c, n_samples=n_samples_per_user)
        all_generated.append(generated.cpu().numpy())

    result = np.concatenate(all_generated, axis=0)
    return (result > threshold).astype(np.float32)
