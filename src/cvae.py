"""
Conditional Variational Autoencoder (CVAE) for generating synthetic
user-item interactions.

Architecture:
  Encoder:  [x; c] → h → (μ, log σ²)       where x = user interaction vector,
  Decoder:  [z; c] → h → x_reconstructed          c = condition (user/item features)

The condition vector c allows the CVAE to generate interactions that respect
user-level or item-level characteristics (e.g., user activity level, item
category), producing more realistic synthetic data than an unconditional VAE.

Loss = Reconstruction (BCE) + β · KL divergence
β-annealing: β ramps from 0→1 over the first N epochs to prevent posterior collapse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Encoder(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim + condition_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([x, c], dim=-1)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        h = F.relu(self.fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, condition_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + condition_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, c], dim=-1)
        h = F.relu(self.fc1(h))
        h = self.dropout(h)
        h = F.relu(self.fc2(h))
        return torch.sigmoid(self.fc_out(h))


class CVAE(nn.Module):
    """
    Conditional VAE for user-item interaction generation.

    Args:
        n_items: number of items (interaction vector dimensionality)
        condition_dim: dimensionality of the condition vector
        hidden_dim: hidden layer size
        latent_dim: latent space dimensionality
    """

    def __init__(self, n_items: int, condition_dim: int, hidden_dim: int = 256,
                 latent_dim: int = 64):
        super().__init__()
        self.n_items = n_items
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim

        self.encoder = Encoder(n_items, condition_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, condition_dim, hidden_dim, n_items)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, c: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(x, c)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z, c)
        return x_recon, mu, logvar

    def generate(self, c: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        device = next(self.parameters()).device
        z = torch.randn(n_samples, self.latent_dim, device=device)
        if c.dim() == 1:
            c = c.unsqueeze(0).expand(n_samples, -1)
        with torch.no_grad():
            return self.decoder(z, c)


def cvae_loss(x_recon: torch.Tensor, x: torch.Tensor,
              mu: torch.Tensor, logvar: torch.Tensor,
              beta: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_loss = F.binary_cross_entropy(x_recon, x, reduction="sum")
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss


def beta_schedule(epoch: int, n_anneal_epochs: int = 20) -> float:
    return min(1.0, epoch / max(n_anneal_epochs, 1))
