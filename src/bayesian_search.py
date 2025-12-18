import optuna
from optuna.trial import Trial
import torch
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

from src.clipping_function import ClippingFunction
from src.dp_optimizer import DPOptimizer
from src.models import get_model
from src.metrics import EarlyStoppingMetrics
from src.utils import get_dataloader


class BayesianSearch:
    def __init__(self, config_path: str, device: str = 'cuda', n_trials: int = 100,
                 multivariate: bool = True, study_name: Optional[str] = None,
                 storage: Optional[str] = None):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.device = device
        self.n_trials = n_trials
        self.multivariate = multivariate
        self.study_name = study_name
        self.storage = storage

        model = get_model(
            self.config['model']['name'],
            num_classes=self.config['dataset']['num_classes'],
            device=device
        )
        self.num_layers = len(list(model.parameters()))

        print(f"Model has {self.num_layers} parameter tensors")
        print(f"Using multivariate TPE: {multivariate}")

    def suggest_parameters(self, trial: Trial) -> Dict[str, Any]:
        params = {'p': [], 'gamma': [], 'omega': [], 'clipping_type': []}

        if self.config['search'].get('uniform_layers', True):
            p_global = [trial.suggest_float(f'p_q{i}', -2.0, 2.0) for i in range(5)]
            gamma_global = [trial.suggest_float(f'gamma_d{i}', -1.0, 1.0) for i in range(5)]
            omega_global = [trial.suggest_float(f'omega_d{i}', -0.5, 0.5) for i in range(4)]
            clipping_type_global = trial.suggest_categorical('clipping_type', [0, 3])

            params['lambda_parallel'] = trial.suggest_float('lambda_parallel', -0.5, 0.5)
            params['lambda_perp'] = trial.suggest_float('lambda_perp', -0.5, 0.5)
            params['rho_geoclip'] = trial.suggest_float('rho_geoclip', 0.0, 1.0)

            params['eta_feedback'] = trial.suggest_float('eta_feedback', 0.0, 0.5)
            params['beta_feedback'] = trial.suggest_float('beta_feedback', 0.5, 0.99)
            params['lambda_error_clip'] = trial.suggest_float('lambda_error_clip', -0.5, 0.5)

            for _ in range(self.num_layers):
                params['p'].append(p_global.copy())
                params['gamma'].append(gamma_global.copy())
                params['omega'].append(omega_global.copy())
                params['clipping_type'].append(clipping_type_global)

        elif 'layer_groups' in self.config['search']:
            num_groups = self.config['search']['layer_groups']
            layers_per_group = self.num_layers // num_groups

            params['lambda_parallel'] = trial.suggest_float('lambda_parallel', -0.5, 0.5)
            params['lambda_perp'] = trial.suggest_float('lambda_perp', -0.5, 0.5)
            params['rho_geoclip'] = trial.suggest_float('rho_geoclip', 0.0, 1.0)
            params['eta_feedback'] = trial.suggest_float('eta_feedback', 0.0, 0.5)
            params['beta_feedback'] = trial.suggest_float('beta_feedback', 0.5, 0.99)
            params['lambda_error_clip'] = trial.suggest_float('lambda_error_clip', -0.5, 0.5)

            group_params = []
            for g in range(num_groups):
                p_group = [trial.suggest_float(f'p_G{g}_q{i}', -2.0, 2.0) for i in range(5)]
                gamma_group = [trial.suggest_float(f'gamma_G{g}_d{i}', -1.0, 1.0) for i in range(5)]
                omega_group = [trial.suggest_float(f'omega_G{g}_d{i}', -0.5, 0.5) for i in range(4)]
                clipping_type_group = trial.suggest_categorical(f'clipping_type_G{g}', [0, 3])
                group_params.append({
                    'p': p_group, 'gamma': gamma_group,
                    'omega': omega_group, 'clipping_type': clipping_type_group
                })

            for layer_idx in range(self.num_layers):
                group_idx = min(layer_idx // layers_per_group, num_groups - 1)
                params['p'].append(group_params[group_idx]['p'].copy())
                params['gamma'].append(group_params[group_idx]['gamma'].copy())
                params['omega'].append(group_params[group_idx]['omega'].copy())
                params['clipping_type'].append(group_params[group_idx]['clipping_type'])

        else:
            params['lambda_parallel'] = trial.suggest_float('lambda_parallel', -0.5, 0.5)
            params['lambda_perp'] = trial.suggest_float('lambda_perp', -0.5, 0.5)
            params['rho_geoclip'] = trial.suggest_float('rho_geoclip', 0.0, 1.0)
            params['eta_feedback'] = trial.suggest_float('eta_feedback', 0.0, 0.5)
            params['beta_feedback'] = trial.suggest_float('beta_feedback', 0.5, 0.99)
            params['lambda_error_clip'] = trial.suggest_float('lambda_error_clip', -0.5, 0.5)

            for layer in range(self.num_layers):
                p_layer = [trial.suggest_float(f'p_L{layer}_q{i}', -2.0, 2.0) for i in range(5)]
                gamma_layer = [trial.suggest_float(f'gamma_L{layer}_d{i}', -1.0, 1.0) for i in range(5)]
                omega_layer = [trial.suggest_float(f'omega_L{layer}_d{i}', -0.5, 0.5) for i in range(4)]
                clipping_type = trial.suggest_categorical(f'clipping_type_L{layer}', [0, 3])

                params['p'].append(p_layer)
                params['gamma'].append(gamma_layer)
                params['omega'].append(omega_layer)
                params['clipping_type'].append(clipping_type)

        return params

    def objective(self, trial: Trial) -> float:
        params = self.suggest_parameters(trial)
        clipping_fn = ClippingFunction(num_layers=self.num_layers, param_dict=params, device=self.device)
        score = self.evaluate_early(clipping_fn, trial)
        return score

    def evaluate_early(self, clipping_fn: ClippingFunction, trial: Trial) -> float:
        import gc
        import random
        import numpy as np

        if self.device == 'cuda':
            torch.cuda.empty_cache()
            gc.collect()

        seed = 42 + trial.number
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

        try:
            model = get_model(
                self.config['model']['name'],
                num_classes=self.config['dataset']['num_classes'],
                device=self.device
            )

            train_loader = get_dataloader(self.config, 'train')
            test_loader = get_dataloader(self.config, 'test')

            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.config['training']['lr'],
                momentum=self.config['training'].get('momentum', 0.9),
                weight_decay=self.config['training'].get('weight_decay', 0.0005)
            )

            num_epochs = self.config['training']['epochs']
            total_steps = self.config['training']['total_steps']
            dp_optimizer = DPOptimizer(
                model=model,
                optimizer=optimizer,
                clipping_function=clipping_fn,
                epsilon_total=self.config['privacy']['epsilon'],
                delta_total=self.config['privacy']['delta'],
                num_steps=total_steps,
                dataset_size=self.config['dataset']['train_size'],
                batch_size=self.config['training']['batch_size'],
                device=self.device
            )

            criterion = torch.nn.CrossEntropyLoss()
            final_accuracy = 0.0

            for epoch in range(num_epochs):
                model.train()

                for batch_idx, (inputs, targets) in enumerate(train_loader):
                    inputs, targets = inputs.to(self.device), targets.to(self.device)

                    dp_optimizer.zero_grad()
                    per_example_grads = dp_optimizer.compute_per_example_gradients(inputs, targets, criterion)
                    dp_optimizer.step_with_grads(per_example_grads)

                    del per_example_grads
                    if batch_idx % 50 == 0:
                        torch.cuda.empty_cache()

                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for test_inputs, test_targets in test_loader:
                        test_inputs, test_targets = test_inputs.to(self.device), test_targets.to(self.device)
                        outputs = model(test_inputs)
                        _, predicted = outputs.max(1)
                        total += test_targets.size(0)
                        correct += predicted.eq(test_targets).sum().item()

                final_accuracy = 100.0 * correct / total
                print(f"  Trial {trial.number} Epoch {epoch}: Test Acc = {final_accuracy:.2f}%")

            print(f"Trial {trial.number}: Final Accuracy = {final_accuracy:.2f}%")

        finally:
            clipping_fn.reset_state()
            if self.device == 'cuda':
                del model, optimizer
                torch.cuda.empty_cache()
                gc.collect()

        return final_accuracy

    def run(self) -> Dict[str, Any]:
        if self.multivariate:
            sampler = optuna.samplers.TPESampler(
                seed=42, multivariate=True, group=True,
                n_startup_trials=20, n_ei_candidates=24,
            )
        else:
            sampler = optuna.samplers.TPESampler(seed=42)

        if self.storage and self.study_name:
            study = optuna.create_study(
                study_name=self.study_name,
                storage=self.storage,
                direction='maximize',
                sampler=sampler,
                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=30),
                load_if_exists=True
            )
            print(f"Study '{self.study_name}' loaded/created. Previous trials: {len(study.trials)}")
        else:
            study = optuna.create_study(
                direction='maximize',
                sampler=sampler,
                pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=30)
            )

        print(f"Starting Bayesian search with {self.n_trials} trials...")
        num_epochs = self.config['training']['epochs']
        print(f"Training for {num_epochs} epochs per trial")

        study.optimize(self.objective, n_trials=self.n_trials, show_progress_bar=True, n_jobs=1)

        print("\n" + "="*50)
        print(f"Best trial: {study.best_trial.number}")
        print(f"Best score: {study.best_value:.4f}")
        print(f"Best params: {study.best_params}")
        print("="*50)

        study_path = Path('results/search_results')
        study_path.mkdir(parents=True, exist_ok=True)
        study.trials_dataframe().to_csv(study_path / 'trials_v2.csv')

        return study.best_params
