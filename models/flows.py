"""
Normalizing flows: RealNVP and MAF.
Exact log_prob, invertible, train by MLE.
"""
from typing import Tuple
import torch
import torch.nn as nn
import numpy as np
from .base import GenerativeModel


def _mask_dim(dim: int, i: int) -> torch.Tensor:
    m = torch.zeros(dim)
    m[i % dim] = 1
    return m


class CouplingBlock(nn.Module):
    """Affine coupling for RealNVP: scale and shift on half dims."""

    def __init__(self, dim: int, hidden: int, mask_parity: int):
        super().__init__()
        self.dim = dim
        self.mask = _mask_dim(dim, mask_parity).view(1, -1)  # 1 for kept, 0 for transformed
        kept = int(self.mask.sum().item())
        self.s_net = nn.Sequential(
            nn.Linear(kept, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim - kept),
        )
        self.t_net = nn.Sequential(
            nn.Linear(kept, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim - kept),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self.mask.to(x.device).flatten().bool()  # (dim,) 1D
        x_a = x[:, mask]   # (B, kept)
        x_b = x[:, ~mask]  # (B, dim - kept)
        s = self.s_net(x_a)
        t = self.t_net(x_a)
        s = torch.tanh(s)
        z_b = (x_b * torch.exp(s) + t).view(x.size(0), -1)
        z = torch.zeros_like(x)
        z[:, mask] = x_a
        z[:, ~mask] = z_b
        log_det = s.sum(dim=-1)
        return z, log_det

    def inverse(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self.mask.to(z.device).flatten().bool()  # (dim,) 1D
        z_a = z[:, mask]
        z_b = z[:, ~mask]
        s = self.s_net(z_a)
        t = self.t_net(z_a)
        s = torch.tanh(s)
        x_b = ((z_b - t) * torch.exp(-s)).view(z.size(0), -1)
        x = torch.zeros_like(z)
        x[:, mask] = z_a
        x[:, ~mask] = x_b
        log_det = -s.sum(dim=-1)
        return x, log_det


class RealNVP(GenerativeModel):
    """RealNVP flow: stack of coupling blocks with alternating masks."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 4,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.blocks = nn.ModuleList([
            CouplingBlock(input_dim, hidden_dim, i) for i in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = 0.0
        z = x
        for b in self.blocks:
            z, ld = b(z)
            log_det = log_det + ld
        return z, log_det

    def inverse(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = 0.0
        x = z
        for b in reversed(self.blocks):
            x, ld = b.inverse(x)
            log_det = log_det + ld
        return x, log_det

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z, log_det = self.forward(x)
        # Base: standard normal
        log_pz = -0.5 * (z ** 2).sum(dim=-1) - 0.5 * self.input_dim * np.log(2 * np.pi)
        return log_pz + log_det

    def sample(self, n: int) -> torch.Tensor:
        z = torch.randn(n, self.input_dim, device=next(self.parameters()).device)
        x, _ = self.inverse(z)
        return x


class MADEBlock(nn.Module):
    """Masked linear layer for MAF: autoregressive dependency."""

    def __init__(self, dim: int, hidden: int, out_dim: int, mask_order: np.ndarray):
        super().__init__()
        self.dim = dim
        self.mask_order = mask_order  # permutation of 0..dim-1
        self.fc = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, out_dim * dim)
        self.out_dim = out_dim
        self._build_mask()

    def _build_mask(self):
        # input j used for output i iff order[j] < order[i]
        m_in = (self.mask_order.reshape(1, -1) < self.mask_order.reshape(-1, 1)).astype(np.float32)
        m_out = np.ones((self.dim, self.out_dim), dtype=np.float32)  # keep all after diagonal
        self.register_buffer("m_in", torch.tensor(m_in))
        self.register_buffer("m_out", torch.tensor(m_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        # row i: masked input for output i (only x_j with order[j]<order[i])
        x_masked = x.unsqueeze(1) * self.m_in.unsqueeze(0)  # (B, dim, dim)
        h = torch.relu(self.fc(x_masked.view(B * self.dim, self.dim)))
        out = self.out(h).view(B * self.dim, self.dim, self.out_dim)
        k = torch.arange(out.size(0), device=out.device)
        result = out[k, k % self.dim, :].view(B, self.dim, self.out_dim)
        return result * self.m_out.unsqueeze(0).unsqueeze(-1)


class MAF(GenerativeModel):
    """Masked Autoregressive Flow: autoregressive scale and shift, then inverse for sampling."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.input_dim = input_dim
        orders = [np.random.permutation(input_dim) for _ in range(num_blocks)]
        self.blocks = nn.ModuleList()
        for i, order in enumerate(orders):
            self.blocks.append(MADEBlock(input_dim, hidden_dim, 2, order))  # 2 = scale and shift

    def _forward_flow(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = 0.0
        z = x
        for b in self.blocks:
            params = b(z)  # (B, dim, 2)
            scale = torch.tanh(params[..., 0])
            shift = params[..., 1]
            z = z * torch.exp(scale) + shift
            log_det = log_det + scale.sum(dim=-1)
        return z, log_det

    def _inverse_flow(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        log_det = 0.0
        x = z
        for b in self.blocks:
            if self.input_dim == 1:
                params = b(x)
                scale = torch.tanh(params[..., 0])
                shift = params[..., 1]
                x = (x - shift) * torch.exp(-scale)
                log_det = log_det - scale.sum(dim=-1)
            else:
                x, ld = self._inverse_flow_sequential(b, x)
                log_det = log_det + ld
        return x, log_det

    def _inverse_flow_sequential(self, block: MADEBlock, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """One block inverse: compute x_i from z_i given x_<i."""
        x = torch.zeros_like(z)
        log_det = 0.0
        for i in range(self.input_dim):
            params = block(x)
            scale = torch.tanh(params[:, i, 0])
            shift = params[:, i, 1]
            x[:, i] = (z[:, i] - shift) * torch.exp(-scale)
            log_det = log_det - scale.sum(dim=-1)
        return x, log_det

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        z, log_det = self._forward_flow(x)
        log_pz = -0.5 * (z ** 2).sum(dim=-1) - 0.5 * self.input_dim * np.log(2 * np.pi)
        return log_pz + log_det

    def sample(self, n: int) -> torch.Tensor:
        device = next(self.parameters()).device
        z = torch.randn(n, self.input_dim, device=device)
        if self.input_dim == 1:
            x, _ = self._inverse_flow(z)
            return x
        x = z
        for b in self.blocks:
            x = self._inverse_flow_sequential(b, x)
        return x
