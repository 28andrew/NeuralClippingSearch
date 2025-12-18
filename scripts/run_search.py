#!/usr/bin/env python3
import argparse
import yaml
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.bayesian_search import BayesianSearch


def main(args):
    N_TRIALS = 2000
    STUDY_NAME = "neural_clipping_v2"
    STORAGE_PATH = "results/search_results/optuna_study.db"

    print("="*70)
    print("Neural Clipping - Bayesian Optimization")
    print("="*70)
    print(f"Trials: {N_TRIALS}")
    print(f"Storage: {STORAGE_PATH}")
    print("="*70)

    Path("results/search_results").mkdir(parents=True, exist_ok=True)
    Path("results/logs").mkdir(parents=True, exist_ok=True)

    storage = f"sqlite:///{STORAGE_PATH}"
    log_file = f"results/logs/search_{N_TRIALS}trials.log"

    class Logger:
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "a")

        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.log.flush()

        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger(log_file)

    print(f"\n{'='*70}")
    print(f"Search started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    search = BayesianSearch(
        config_path=args.config,
        device='cuda' if args.gpu else 'cpu',
        n_trials=N_TRIALS,
        multivariate=True,
        study_name=STUDY_NAME,
        storage=storage
    )

    best_params_flat = search.run()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    num_layers = 62

    if config['search'].get('uniform_layers', True):
        best_params = {
            'p': [[best_params_flat[f'p_q{i}'] for i in range(5)] for _ in range(num_layers)],
            'gamma': [[best_params_flat[f'gamma_d{i}'] for i in range(5)] for _ in range(num_layers)],
            'omega': [[best_params_flat[f'omega_d{i}'] for i in range(4)] for _ in range(num_layers)],
            'clipping_type': [best_params_flat['clipping_type'] for _ in range(num_layers)],
            'lambda_parallel': best_params_flat.get('lambda_parallel', 0.0),
            'lambda_perp': best_params_flat.get('lambda_perp', 0.0),
            'rho_geoclip': best_params_flat.get('rho_geoclip', 0.0),
            'eta_feedback': best_params_flat.get('eta_feedback', 0.0),
            'beta_feedback': best_params_flat.get('beta_feedback', 0.9),
            'lambda_error_clip': best_params_flat.get('lambda_error_clip', 0.0),
        }
    else:
        best_params = {
            'p': [[best_params_flat.get(f'p_q{i}', 0.0) for i in range(5)] for _ in range(num_layers)],
            'gamma': [[best_params_flat.get(f'gamma_d{i}', 0.0) for i in range(5)] for _ in range(num_layers)],
            'omega': [[best_params_flat.get(f'omega_d{i}', 0.0) for i in range(4)] for _ in range(num_layers)],
            'clipping_type': [best_params_flat.get('clipping_type', 3) for _ in range(num_layers)],
            'lambda_parallel': best_params_flat.get('lambda_parallel', 0.0),
            'lambda_perp': best_params_flat.get('lambda_perp', 0.0),
            'rho_geoclip': best_params_flat.get('rho_geoclip', 0.0),
            'eta_feedback': best_params_flat.get('eta_feedback', 0.0),
            'beta_feedback': best_params_flat.get('beta_feedback', 0.9),
            'lambda_error_clip': best_params_flat.get('lambda_error_clip', 0.0),
        }

    output_path = Path('results/best_params.yaml')
    with open(output_path, 'w') as f:
        yaml.dump(best_params, f)

    print(f"\n{'='*70}")
    print(f"Search completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Best parameters saved to: {output_path}")
    print("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run Bayesian search for neural clipping")
    parser.add_argument('--config', type=str, default='configs/search_config.yaml')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    main(args)
