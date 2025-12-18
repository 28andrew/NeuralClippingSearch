import torch
import numpy as np
from typing import List, Dict, Optional


class EarlyStoppingMetrics:
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.loss_history = []
        self.grad_norms = []
        self.gas_history = []

    def update(self, loss: float, grad_norm: float, gas: Optional[float] = None):
        self.loss_history.append(loss)
        self.grad_norms.append(grad_norm)
        if gas is not None:
            self.gas_history.append(gas)

    def compute_gradient_alignment(self, clipped_grad: torch.Tensor, true_grad: torch.Tensor) -> float:
        clipped_flat = clipped_grad.flatten()
        true_flat = true_grad.flatten()
        cos_sim = torch.dot(clipped_flat, true_flat) / (
            torch.norm(clipped_flat) * torch.norm(true_flat) + 1e-10
        )
        return cos_sim.item()

    def compute_gradient_snr(self) -> float:
        if len(self.grad_norms) < self.window_size:
            return 0.0
        recent = self.grad_norms[-self.window_size:]
        mean_norm = np.mean(recent)
        var_norm = np.var(recent)
        snr = (mean_norm ** 2) / (var_norm + 1e-10)
        return snr

    def compute_loss_slope(self) -> float:
        if len(self.loss_history) < self.window_size:
            return 0.0
        recent = self.loss_history[-self.window_size:]
        t = np.arange(len(recent))
        slope, _ = np.polyfit(t, recent, 1)
        return abs(slope)

    def compute_loss_variance(self) -> float:
        if len(self.loss_history) < self.window_size:
            return 0.0
        recent = self.loss_history[-self.window_size:]
        return np.var(recent)

    def compute_composite_score(self, weights: Optional[Dict[str, float]] = None) -> float:
        if weights is None:
            weights = {'gas': 1.0, 'snr': 0.5, 'loss_slope': 2.0, 'loss_var': -1.0}

        gas = np.mean(self.gas_history) if self.gas_history else 0.0
        snr = self.compute_gradient_snr()
        slope = self.compute_loss_slope()
        var = self.compute_loss_variance()

        gas_norm = (gas + 1) / 2
        snr_norm = min(snr / 10.0, 1.0)
        slope_norm = min(slope / 0.01, 1.0)
        var_norm = max(1.0 - var, 0.0)

        score = (
            weights['gas'] * gas_norm +
            weights['snr'] * snr_norm +
            weights['loss_slope'] * slope_norm +
            weights['loss_var'] * var_norm
        )
        return score

    def get_summary(self) -> Dict[str, float]:
        return {
            'gas_mean': np.mean(self.gas_history) if self.gas_history else 0.0,
            'snr': self.compute_gradient_snr(),
            'loss_slope': self.compute_loss_slope(),
            'loss_var': self.compute_loss_variance(),
            'composite_score': self.compute_composite_score()
        }
