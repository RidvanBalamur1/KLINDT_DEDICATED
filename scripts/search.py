"""Hyperparameter search using Optuna.

Usage:
    python scripts/search.py --config configs/default.yaml
    python scripts/search.py --config configs/default.yaml --n-trials 50
"""
import argparse
import os
import pickle
import sys

import optuna
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from klindt import load_data, create_dataloaders
from klindt.model import KlindtModel
from klindt.metrics import correlation

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
parser.add_argument('--n-trials', type=int, default=None)
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

# ── Data ──────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
raw_data = load_data(cfg['data_path'])
dataloaders = create_dataloaders(raw_data, batch_size=cfg.get('batch_size', 32),
                                  cell_ids=cfg.get('cell_ids'))

imgs, resp = next(iter(dataloaders['train']))
input_size = imgs.shape[2]
in_channels = imgs.shape[1]
n_neurons = resp.shape[1]
print(f"Device: {device} | Input: {in_channels}ch {input_size}x{input_size} | Neurons: {n_neurons}")

n_on    = cfg.get('n_on_kernels', 2)
n_off   = cfg.get('n_off_kernels', 2)
n_mixed = cfg.get('n_mixed_kernels', 0)
n_trials        = args.n_trials or cfg.get('n_trials', 50)
n_epochs_search = cfg.get('num_epochs_search', 80)


def _val_corr(model) -> float:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for im, re in dataloaders['validation']:
            preds.append(model(im.to(device)).cpu())
            targets.append(re)
    return correlation(torch.cat(preds), torch.cat(targets)).mean().item()


def objective(trial: optuna.Trial) -> float:
    smoothness_reg  = trial.suggest_float('smoothness_reg',  1e-6, 1e-1, log=True)
    center_mass_reg = trial.suggest_float('center_mass_reg', 1e-4, 4e-1, log=True)
    mask_reg        = trial.suggest_float('mask_reg',        1e-6, 1e-1, log=True)
    learning_rate   = trial.suggest_float('learning_rate',   1e-3, 1e-1, log=True)
    kernel_size     = trial.suggest_int('kernel_size', 13, 24)

    model = KlindtModel(
        image_size=input_size, in_channels=in_channels,
        kernel_size=kernel_size,
        n_on=n_on, n_off=n_off, n_mixed=n_mixed,
        n_neurons=n_neurons,
        smoothness_reg=smoothness_reg,
        center_mass_reg=center_mass_reg,
        mask_reg=mask_reg,
        weights_reg=cfg.get('weights_reg', 1.32e-3),
        batch_norm=cfg.get('batch_norm', True),
        dropout=cfg.get('dropout_rate', 0.2),
        final_relu=cfg.get('final_relu', True),
        seed=42,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.PoissonNLLLoss(log_input=False)
    best_corr, no_improve = -float('inf'), 0

    for _ in range(n_epochs_search):
        model.train()
        for im, re in dataloaders['train']:
            im, re = im.to(device), re.to(device)
            optimizer.zero_grad()
            (criterion(model(im), re) + model.regularizer()).backward()
            optimizer.step()

        vc = _val_corr(model)
        if vc > best_corr:
            best_corr = vc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 10:
                break

    return best_corr


def _callback(study: optuna.Study, trial: optuna.Trial):
    params_str = ', '.join(f'{k}={v:.4g}' for k, v in trial.params.items())
    print(f"Trial {trial.number+1}: val_corr={trial.value:.4f} | {params_str}")
    best = study.best_trial
    print(f"  Best so far: trial {best.number+1}, val_corr={best.value:.4f}")


# ── Run search ────────────────────────────────────────────────────────────────
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=n_trials, callbacks=[_callback])

print(f"\nBest val_corr : {study.best_value:.4f}")
print(f"Best params   : {study.best_params}")

# ── Save ──────────────────────────────────────────────────────────────────────
output_dir = cfg.get('output_dir', 'outputs')
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.join(output_dir, 'best_params.pkl')
with open(save_path, 'wb') as f:
    pickle.dump({'best_params': study.best_params, 'best_value': study.best_value}, f)

print(f"\nSaved best params → {save_path}")
print(f"BEST_PARAMS_PATH: {save_path}")
