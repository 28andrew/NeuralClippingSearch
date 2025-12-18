import torch
from typing import List, Dict, Any, Optional, Tuple
import math


class SubspaceTracker:
    def __init__(self, grad_dim: int, rank: int = 10, decay: float = 0.99,
                 update_freq: int = 10, device: str = 'cuda'):
        self.grad_dim = grad_dim
        self.rank = min(rank, grad_dim)
        self.decay = decay
        self.update_freq = update_freq
        self.device = device
        self.U = None
        self.grad_buffer = []
        self.max_buffer_size = 32
        self.step_count = 0
        self.initialized = False

    def update(self, noisy_grad: torch.Tensor) -> None:
        g_flat = noisy_grad.flatten()
        self.grad_buffer.append(g_flat.detach())
        if len(self.grad_buffer) > self.max_buffer_size:
            self.grad_buffer.pop(0)
        self.step_count += 1
        if self.step_count % self.update_freq == 0 and len(self.grad_buffer) >= self.rank:
            self._update_subspace()

    def _update_subspace(self) -> None:
        if len(self.grad_buffer) < self.rank:
            return
        G = torch.stack(self.grad_buffer)
        G_centered = G - G.mean(dim=0, keepdim=True)
        try:
            if G_centered.shape[1] <= 2000:
                U, S, Vh = torch.linalg.svd(G_centered, full_matrices=False)
                self.U = Vh[:self.rank].T
            else:
                k = self.rank
                n = G_centered.shape[1]
                omega = torch.randn(n, k + 10, device=self.device)
                Y = G_centered.T @ (G_centered @ omega)
                Q, _ = torch.linalg.qr(Y)
                self.U = Q[:, :self.rank]
            self.initialized = True
        except Exception:
            self.U = torch.randn(self.grad_buffer[0].shape[0], self.rank, device=self.device)
            self.U, _ = torch.linalg.qr(self.U)
            self.initialized = True

    def get_subspace(self) -> Optional[torch.Tensor]:
        return self.U

    def project_parallel(self, g: torch.Tensor) -> torch.Tensor:
        if self.U is None:
            return torch.zeros_like(g)
        g_flat = g.flatten()
        coords = self.U.T @ g_flat
        g_parallel = self.U @ coords
        return g_parallel.view_as(g)

    def project_perp(self, g: torch.Tensor) -> torch.Tensor:
        return g - self.project_parallel(g)


class ClippingFunction:
    def __init__(self, num_layers: int, param_dict: Dict[str, Any], device: str = 'cuda',
                 tau_min: float = 1e-3, subspace_rank: int = 10):
        self.num_layers = num_layers
        self.device = device
        self.tau_min = tau_min
        self.subspace_rank = subspace_rank

        self.p = torch.tensor(param_dict['p'], device=device, dtype=torch.float32)
        self.gamma = torch.tensor(param_dict['gamma'], device=device, dtype=torch.float32)
        self.omega = torch.tensor(param_dict['omega'], device=device, dtype=torch.float32)
        self.clipping_type = param_dict['clipping_type']

        self.lambda_parallel = param_dict.get('lambda_parallel', 0.0)
        self.lambda_perp = param_dict.get('lambda_perp', 0.0)
        self.rho_geoclip = param_dict.get('rho_geoclip', 0.0)

        self.eta_feedback = param_dict.get('eta_feedback', 0.0)
        self.beta_feedback = param_dict.get('beta_feedback', 0.9)
        self.lambda_error_clip = param_dict.get('lambda_error_clip', 0.0)

        self.subspace_trackers: Dict[int, SubspaceTracker] = {}
        self.error_state: Dict[int, torch.Tensor] = {}

    def _get_subspace_tracker(self, layer_idx: int, grad_dim: int) -> SubspaceTracker:
        if layer_idx not in self.subspace_trackers:
            self.subspace_trackers[layer_idx] = SubspaceTracker(
                grad_dim=grad_dim, rank=self.subspace_rank, device=self.device
            )
        return self.subspace_trackers[layer_idx]

    def _get_error_state(self, layer_idx: int, grad_shape: torch.Size) -> torch.Tensor:
        if layer_idx not in self.error_state:
            self.error_state[layer_idx] = torch.zeros(grad_shape, device=self.device)
        return self.error_state[layer_idx]

    def _clip_vector(self, v: torch.Tensor, tau: float, clipping_type: int) -> torch.Tensor:
        v_norm = torch.norm(v)
        if v_norm < 1e-10:
            return v
        if clipping_type == 0:
            return v / max(1.0, v_norm.item() / tau)
        elif clipping_type == 3:
            return v * tau / (tau + v_norm)
        else:
            return v / max(1.0, v_norm.item() / tau)

    def compute_threshold(self, prev_clipped_grads: Optional[List[torch.Tensor]],
                          layer_idx: int, step: int, total_steps: int) -> float:
        if prev_clipped_grads is None or len(prev_clipped_grads) == 0:
            return 1.0

        norms = torch.stack([torch.norm(g.flatten()) for g in prev_clipped_grads])
        quantiles = [0.25, 0.50, 0.75, 0.90, 0.95]
        quantile_values = torch.tensor(
            [torch.quantile(norms, q) for q in quantiles],
            device=self.device, dtype=torch.float32
        )

        p_weights = torch.softmax(self.p[layer_idx], dim=0)
        tau_quant = torch.sum(p_weights * quantile_values)

        t_norm = step / total_steps
        temporal_features = torch.tensor([
            1.0, t_norm, t_norm ** 2,
            torch.sin(torch.tensor(2 * torch.pi * t_norm)),
            torch.cos(torch.tensor(2 * torch.pi * t_norm))
        ], device=self.device, dtype=torch.float32)

        temporal_scale = torch.exp(torch.dot(self.gamma[layer_idx], temporal_features))
        tau_time = tau_quant * temporal_scale

        mu_norm = torch.mean(norms)
        sigma_norm = torch.std(norms)
        percentile_99 = torch.quantile(norms, 0.99)

        stat_features = torch.tensor([
            mu_norm, sigma_norm, mu_norm / (sigma_norm + 1e-8), percentile_99
        ], device=self.device, dtype=torch.float32)

        stat_scale = 1.0 + torch.dot(self.omega[layer_idx], stat_features)
        tau_final = tau_time * stat_scale

        return max(tau_final.item(), self.tau_min)

    def clip_gradient(self, grad: torch.Tensor, tau: float, layer_idx: int) -> torch.Tensor:
        clipping_type = self.clipping_type[layer_idx]
        if clipping_type == 0:
            grad_norm = torch.norm(grad)
            return grad / max(1.0, grad_norm.item() / tau)
        elif clipping_type == 3:
            grad_norm = torch.norm(grad)
            return grad * tau / (tau + grad_norm)
        else:
            grad_norm = torch.norm(grad)
            return grad / max(1.0, grad_norm.item() / tau)

    def clip_gradient_geoclip(self, grad: torch.Tensor, tau: float, layer_idx: int,
                               subspace_tracker: SubspaceTracker) -> Tuple[torch.Tensor, float, float]:
        clipping_type = self.clipping_type[layer_idx]
        tau_parallel = math.exp(self.lambda_parallel) * tau
        tau_perp = math.exp(self.lambda_perp) * tau

        U = subspace_tracker.get_subspace()
        if U is None:
            g_clipped = self.clip_gradient(grad, tau, layer_idx)
            return g_clipped, tau, tau

        g_flat = grad.flatten()
        coords_parallel = U.T @ g_flat
        coords_clipped = self._clip_vector(coords_parallel, tau_parallel, clipping_type)
        g_parallel_clipped = U @ coords_clipped

        g_perp = g_flat - (U @ (U.T @ g_flat))
        g_perp_clipped = self._clip_vector(g_perp, tau_perp, clipping_type)

        g_geoclip_flat = g_parallel_clipped + g_perp_clipped
        g_geoclip = g_geoclip_flat.view_as(grad)

        return g_geoclip, tau_parallel, tau_perp

    def apply(self, grads_current: List[torch.Tensor], grads_prev_clipped: Optional[List[torch.Tensor]],
              step: int, total_steps: int, layer_idx: int, noise_multiplier: float,
              clipping_norm: float, batch_size: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        grad_shape = grads_current[0].shape
        grad_dim = grads_current[0].numel()

        subspace_tracker = self._get_subspace_tracker(layer_idx, grad_dim)
        tau_base = clipping_norm
        tau = self.compute_threshold(grads_prev_clipped, layer_idx, step, total_steps)
        tau = max(min(tau, tau_base * 5.0), tau_base * 0.2)

        tau_parallel = math.exp(self.lambda_parallel) * tau
        tau_perp = math.exp(self.lambda_perp) * tau

        sum_clipped = None
        sum_clipping_error = None
        clipped_for_next = []
        using_geoclip = self.rho_geoclip > 0 and subspace_tracker.initialized

        for i, grad in enumerate(grads_current):
            g_standard = self.clip_gradient(grad, tau, layer_idx)

            if using_geoclip:
                g_geoclip, _, _ = self.clip_gradient_geoclip(grad, tau, layer_idx, subspace_tracker)
                g_out = (1 - self.rho_geoclip) * g_standard + self.rho_geoclip * g_geoclip
            else:
                g_out = g_standard

            if sum_clipped is None:
                sum_clipped = g_out.clone()
                sum_clipping_error = (grad - g_out).detach().clone()
            else:
                sum_clipped = sum_clipped + g_out
                sum_clipping_error = sum_clipping_error + (grad - g_out).detach()

            if i % 4 == 0 and len(clipped_for_next) < 64:
                clipped_for_next.append(g_out.detach())

        geoclip_sensitivity = math.sqrt(tau_parallel**2 + tau_perp**2)
        if using_geoclip:
            S_t = (1 - self.rho_geoclip) * tau + self.rho_geoclip * geoclip_sensitivity
        else:
            S_t = tau

        noise_std = noise_multiplier * S_t
        noise = torch.randn_like(sum_clipped) * noise_std
        noisy_sum = sum_clipped + noise

        tau_e = math.exp(self.lambda_error_clip) * tau

        if self.eta_feedback > 0:
            e_t = self._get_error_state(layer_idx, grad_shape)
            e_clipped = self._clip_vector(e_t.flatten(), tau_e, self.clipping_type[layer_idx])
            e_clipped = e_clipped.view_as(e_t)
            noisy_sum = noisy_sum + self.eta_feedback * e_clipped * batch_size

        private_grad = noisy_sum / batch_size

        if self.eta_feedback > 0:
            e_t = self._get_error_state(layer_idx, grad_shape)
            avg_clipping_error = sum_clipping_error / batch_size
            self.error_state[layer_idx] = (
                self.beta_feedback * e_t + (1 - self.beta_feedback) * avg_clipping_error
            )

        subspace_tracker.update(private_grad.detach())

        return private_grad, clipped_for_next

    def reset_state(self) -> None:
        self.error_state.clear()
        self.subspace_trackers.clear()
