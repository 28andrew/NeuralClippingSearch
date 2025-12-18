import numpy as np


def compute_privacy_budget(
    epsilon_total: float,
    delta_total: float,
    num_steps: int,
    num_layers: int,
    dataset_size: int,
    batch_size: int
) -> tuple[float, float, float]:
    q = batch_size / dataset_size
    steps_baseline = 39100
    eps_baseline = 4.0
    noise_baseline = 1.1
    noise_multiplier = noise_baseline * (eps_baseline / epsilon_total) * np.sqrt(num_steps / steps_baseline)
    clipping_norm = 1.0
    return noise_multiplier, clipping_norm, q


def compute_noise_multiplier(epsilon: float, delta: float) -> float:
    return np.sqrt(2 * np.log(1.25 / delta)) / epsilon


def verify_privacy_budget(
    epsilon_op: float,
    delta_op: float,
    num_steps: int,
    num_layers: int
) -> tuple[float, float]:
    K = num_steps * num_layers
    epsilon_total = np.sqrt(2 * K * np.log(1.0 / delta_op)) * epsilon_op
    delta_total = K * delta_op
    return epsilon_total, delta_total
