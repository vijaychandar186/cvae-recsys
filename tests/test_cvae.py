"""CVAE model tests — pure PyTorch, no external data."""

import pytest
import torch
import numpy as np
from src.cvae import CVAE, cvae_loss, beta_schedule, Encoder, Decoder


def test_encoder_output_shapes():
    enc = Encoder(input_dim=100, condition_dim=3, hidden_dim=64, latent_dim=16)
    x = torch.randn(8, 100)
    c = torch.randn(8, 3)
    mu, logvar = enc(x, c)
    assert mu.shape == (8, 16)
    assert logvar.shape == (8, 16)


def test_decoder_output_shapes():
    dec = Decoder(latent_dim=16, condition_dim=3, hidden_dim=64, output_dim=100)
    z = torch.randn(8, 16)
    c = torch.randn(8, 3)
    out = dec(z, c)
    assert out.shape == (8, 100)
    assert (out >= 0).all() and (out <= 1).all()


def test_cvae_forward():
    model = CVAE(n_items=100, condition_dim=3, hidden_dim=64, latent_dim=16)
    x = torch.rand(8, 100)
    c = torch.randn(8, 3)
    x_recon, mu, logvar = model(x, c)
    assert x_recon.shape == x.shape
    assert mu.shape == (8, 16)


def test_cvae_generate():
    model = CVAE(n_items=100, condition_dim=3, hidden_dim=64, latent_dim=16)
    c = torch.randn(3)
    generated = model.generate(c, n_samples=5)
    assert generated.shape == (5, 100)
    assert (generated >= 0).all() and (generated <= 1).all()


def test_cvae_loss():
    x = torch.rand(8, 100)
    x_recon = torch.rand(8, 100)
    mu = torch.randn(8, 16)
    logvar = torch.randn(8, 16)
    total, recon, kl = cvae_loss(x_recon, x, mu, logvar, beta=1.0)
    assert total.item() > 0
    assert recon.item() >= 0
    assert kl.item() >= 0
    assert abs(total.item() - (recon.item() + kl.item())) < 1e-3


def test_beta_annealing():
    assert beta_schedule(0, 20) == 0.0
    assert beta_schedule(10, 20) == 0.5
    assert beta_schedule(20, 20) == 1.0
    assert beta_schedule(30, 20) == 1.0


def test_kl_zero_for_standard_normal():
    mu = torch.zeros(8, 16)
    logvar = torch.zeros(8, 16)
    x = torch.rand(8, 100)
    _, _, kl = cvae_loss(x, x, mu, logvar)
    assert kl.item() < 1e-5


def test_reparameterize_stochastic():
    model = CVAE(n_items=50, condition_dim=2, hidden_dim=32, latent_dim=8)
    mu = torch.zeros(4, 8)
    logvar = torch.ones(4, 8)
    z1 = model.reparameterize(mu, logvar)
    z2 = model.reparameterize(mu, logvar)
    assert not torch.allclose(z1, z2)
