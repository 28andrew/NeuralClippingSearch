import torch
from src.clipping_function import ClippingFunction
from src.privacy_accounting import compute_privacy_budget


class DPOptimizer:
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 clipping_function: ClippingFunction, epsilon_total: float, delta_total: float,
                 num_steps: int, dataset_size: int, batch_size: int, device: str = 'cuda'):
        self.model = model
        self.optimizer = optimizer
        self.clipping_fn = clipping_function
        self.batch_size = batch_size
        self.device = device
        self.step_count = 0
        self.num_steps = num_steps

        self.num_layers = len(list(model.parameters()))

        self.noise_multiplier, self.clipping_norm, self.q = compute_privacy_budget(
            epsilon_total, delta_total, num_steps, self.num_layers, dataset_size, batch_size
        )

        print(f"Privacy budget: eps={epsilon_total}, delta={delta_total}")
        print(f"Noise multiplier: {self.noise_multiplier:.4f}, Clipping norm: {self.clipping_norm}")
        print(f"Total training steps: {num_steps}")

        self.prev_clipped_grads = [None] * self.num_layers
        self.per_example_grads_list = None

    def compute_per_example_gradients(self, inputs, targets, criterion):
        batch_size = inputs.size(0)
        per_example_grads = [[] for _ in range(self.num_layers)]

        for i in range(batch_size):
            self.optimizer.zero_grad()
            input_i = inputs[i:i+1]
            target_i = targets[i:i+1]
            output = self.model(input_i)
            loss = criterion(output, target_i)
            loss.backward()

            for layer_idx, param in enumerate(self.model.parameters()):
                if param.grad is not None:
                    per_example_grads[layer_idx].append(param.grad.clone())

        self.per_example_grads_list = per_example_grads
        return per_example_grads

    def step(self):
        if self.per_example_grads_list is None:
            raise RuntimeError("Must call compute_per_example_gradients() before step()")

        self.optimizer.zero_grad()

        for layer_idx, param in enumerate(self.model.parameters()):
            grads_current = self.per_example_grads_list[layer_idx]
            if len(grads_current) == 0:
                continue

            grads_prev = self.prev_clipped_grads[layer_idx]

            private_grad, clipped = self.clipping_fn.apply(
                grads_current=grads_current,
                grads_prev_clipped=grads_prev,
                step=self.step_count,
                total_steps=self.num_steps,
                layer_idx=layer_idx,
                noise_multiplier=self.noise_multiplier,
                clipping_norm=self.clipping_norm,
                batch_size=len(grads_current)
            )

            param.grad = private_grad
            self.prev_clipped_grads[layer_idx] = clipped

        self.optimizer.step()
        self.step_count += 1
        self.per_example_grads_list = None

    def step_with_grads(self, per_example_grads_list):
        self.optimizer.zero_grad()

        for layer_idx, param in enumerate(self.model.parameters()):
            grads_current = per_example_grads_list[layer_idx]
            if len(grads_current) == 0:
                continue

            grads_prev = self.prev_clipped_grads[layer_idx]

            private_grad, clipped = self.clipping_fn.apply(
                grads_current=grads_current,
                grads_prev_clipped=grads_prev,
                step=self.step_count,
                total_steps=self.num_steps,
                layer_idx=layer_idx,
                noise_multiplier=self.noise_multiplier,
                clipping_norm=self.clipping_norm,
                batch_size=len(grads_current)
            )

            param.grad = private_grad
            self.prev_clipped_grads[layer_idx] = clipped

        self.optimizer.step()
        self.step_count += 1
        self.per_example_grads_list = None

    def zero_grad(self):
        self.optimizer.zero_grad()
        self.per_example_grads_list = None
