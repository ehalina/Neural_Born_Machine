import os
import torch
import torch.utils.data as data
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from typing import Optional, Dict, Any


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_data: np.ndarray,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_data = torch.tensor(train_data, dtype=torch.float32)
        self.dataset = data.TensorDataset(self.train_data)
        batch_size = config["training"]["batch_size"]
        if isinstance(batch_size, str):
            batch_size = int(batch_size)
        self.loader = data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )
        lr = config["training"]["lr"]
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(lr) if not isinstance(lr, (int, float)) else lr,
        )
        save_dir = config["training"].get("save_dir", "runs")
        self.run_name = config.get("run_name", "default")
        self.log_dir = os.path.join(save_dir, self.run_name)
        self.writer = SummaryWriter(self.log_dir)
        self.global_step = 0

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_nll = 0.0
        n_batches = 0
        for (batch,) in self.loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            nll = self.model.nll_loss(batch)
            nll.backward()
            self.optimizer.step()
            total_nll += nll.item()
            n_batches += 1
            if self.global_step % self.config["training"].get("log_interval", 100) == 0:
                self.writer.add_scalar("train/nll", nll.item(), self.global_step)
            self.global_step += 1
        return total_nll / max(n_batches, 1)

    def run(self):
        epochs = self.config["training"]["epochs"]
        ckpt_interval = self.config["training"].get("checkpoint_interval", 10)
        for epoch in range(1, epochs + 1):
            avg_nll = self.train_epoch(epoch)
            self.writer.add_scalar("epoch/nll", avg_nll, epoch)
            if epoch % ckpt_interval == 0:
                self.save_checkpoint(epoch)
        self.save_checkpoint(epochs)
        self.writer.close()

    def save_checkpoint(self, epoch: int):
        path = os.path.join(self.log_dir, f"ckpt_epoch_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": self.config,
        }, path)
