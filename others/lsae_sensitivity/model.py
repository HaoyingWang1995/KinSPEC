"""Model, loss and schedule extracted from LSAE_mol_training_v4."""

import os, random
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass(frozen=True)
class SAEConfig:
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim: int = 4096
    latent_dim: int = 1024

    # Training
    batch_size: int = 512
    epochs: int = 200
    learning_rate: float = 1e-3

    # Loss weights
    sparsity_lambda: float = 0.3
    decoder_weight_lambda: float = 1e-3
    specialization_lambda: float = 10.0
    reconstruction_priority: float = 3.0

    # Specialist‑initialisation
    n_specialists: int = 150
    specialist_conn_range: Tuple[int, int] = (5, 15)


class SparseLinearAE(nn.Module):
    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Linear(cfg.input_dim, cfg.latent_dim)
        self.decoder = nn.Linear(cfg.latent_dim, cfg.input_dim)
        self.specialization_weight: float = 0.0
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.encoder.weight)
        nn.init.xavier_uniform_(self.decoder.weight)
        with torch.no_grad():
            n_spec = min(self.cfg.n_specialists, self.cfg.latent_dim)
            spec_idx = torch.randperm(self.cfg.latent_dim)[:n_spec]
            for idx in spec_idx:
                n_conn = torch.randint(*self.cfg.specialist_conn_range, (1,)).item()
                conn_idx = torch.randperm(self.cfg.input_dim)[:n_conn]
                scale = 2.0 / np.sqrt(n_conn)
                self.encoder.weight[idx, conn_idx] *= scale
                self.decoder.weight[conn_idx, idx] *= scale

    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent

    # -------- Loss components --------
    def specialization_loss(self, x, latent):
        bit1 = (x == 1).float()
        if bit1.sum() == 0:
            return torch.tensor(0.0, device=x.device)
        avg_b1 = bit1.mean(dim=0)
        latent_abs = latent.abs().mean(dim=0)
        decoder_abs = self.decoder.weight.abs()
        affinity = latent_abs * torch.matmul(avg_b1, decoder_abs)
        sorted_aff, _ = torch.sort(affinity, descending=True)
        # concentration = sorted_aff[:100].sum() / (sorted_aff.sum() + 1e-8)
        # return torch.relu(0.7 - concentration) * 0.1

        top_k_primary, top_k_secondary, target_ratio_primary, target_ratio_secondary = (
            500,
            600,
            0.99,
            0.993,
        )

        concentration_primary = sorted_aff[:top_k_primary].sum() / (
            sorted_aff.sum() + 1e-8
        )
        concentration_secondary = sorted_aff[:top_k_secondary].sum() / (
            sorted_aff.sum() + 1e-8
        )

        penalty_primary = F.softplus(target_ratio_primary - concentration_primary) * 0.1
        penalty_secondary = (
            F.softplus(target_ratio_secondary - concentration_secondary) * 0.04
        )

        max_share_limit = 0.03
        penalty_max = (
            F.relu(sorted_aff[0] / (sorted_aff.sum() + 1e-8) - max_share_limit) * 0.025
        )
        penalty = penalty_primary + penalty_secondary + penalty_max

        return penalty

    def sparsity_loss(self, latent):
        mean_act = latent.abs().mean()
        l1_term = mean_act
        return l1_term

    def weight_balance_loss(self):
        return self.decoder.weight.T.norm(dim=1).std()

    def total_loss(self, x, recon, latent):
        cfg = self.cfg
        alpha = 3.0
        bit1_mask = (x == 1).float()
        recon_err = F.mse_loss(recon, x, reduction="none")
        recon_loss = ((1 + alpha * bit1_mask) * recon_err).mean()
        sparsity = self.sparsity_loss(latent)
        balance = self.weight_balance_loss()
        spec = self.specialization_loss(x, latent)
        total = (
            cfg.reconstruction_priority * recon_loss
            + cfg.sparsity_lambda * sparsity
            + cfg.decoder_weight_lambda * balance
            + self.specialization_weight * spec
        )
        return total, recon_loss.item(), sparsity.item(), balance.item(), spec.item()


def spec_schedule(epoch: int, cfg: SAEConfig, warm_epochs: int = 80) -> float:

    progress = min(epoch / warm_epochs, 1.0)
    return cfg.specialization_lambda * (progress**1.2)
