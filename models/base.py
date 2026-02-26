import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class GenerativeModel(nn.Module, ABC):
    """Base for models that define log_prob and sample."""

    @abstractmethod
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def sample(self, n: int) -> torch.Tensor:
        pass

    def nll_loss(self, x: torch.Tensor) -> torch.Tensor:
        return -self.log_prob(x).mean()
