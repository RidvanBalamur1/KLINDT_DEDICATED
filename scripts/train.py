"""Train the Klindt dedicated ON/OFF/Mixed model.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --best-params outputs/best_params.pkl
"""
import argparse
import os
import pickle
import sys
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from klindt import load_data, create_dataloaders, train, compute_metrics
from klindt.model import KlindtModel
from klindt.metrics import bootstrap_reliability

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--config', required=True)
parser.add_argument('--best-params', default=None,
                    help='Path to best_params.pkl produced by scripts/search.py')
args = parser.parse_args()

with open(args.config) as f:
    cfg = yaml.safe_load(f)

# ── Load best params (search overrides config for tuned keys) ─────────────────
best_params = {}
params_path = args.best_params or cfg.get('best_params_path')
if params_path and os.path.exists(params_path):
    with open(params_path, 'rb') as f:
        best_params = pickle.load(f).get('best_params', {})
    print(f"Loaded best params from: {params_path}")


def _get(key, default):
    """best_params wins over config, config wins over default."""
    return best_params.get(key, cfg.get(key, default))


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Data ──────────────────────────────────────────────────────────────────────
raw_data = load_data(cfg['data_path'])
cell_ids = cfg.get('cell_ids')
dataloaders = create_dataloaders(raw_data, batch_size=cfg.get('batch_size', 32),
                                  cell_ids=cell_ids)

imgs, resp = next(iter(dataloaders['train']))
input_size  = imgs.shape[2]
in_channels = imgs.shape[1]
n_neurons   = resp.shape[1]
print(f"Input: {in_channels}ch {input_size}×{input_size} | Neurons: {n_neurons}")

# Resolve cell_ids for saving (fall back to all cells from data)
if cell_ids is None:
    cell_ids = raw_data.get('all_cells', list(range(n_neurons)))

# ── Build model config ────────────────────────────────────────────────────────
kernel_size = int(_get('kernel_size', cfg.get('kernel_sizes', [24])[0]))

model_cfg = dict(
    image_size      = input_size,
    in_channels     = in_channels,
    kernel_size     = kernel_size,
    n_on            = cfg.get('n_on_kernels', 2),
    n_off           = cfg.get('n_off_kernels', 2),
    n_mixed         = cfg.get('n_mixed_kernels', 0),
    n_neurons       = n_neurons,
    activation      = cfg.get('activation', 'relu'),
    init_sigma      = cfg.get('init_sigma', 0.28),
    smoothness_reg  = _get('smoothness_reg',  1e-4),
    center_mass_reg = _get('center_mass_reg', 0.0),
    mask_reg        = _get('mask_reg',        1e-4),
    weights_reg     = _get('weights_reg',     1.32e-3),
    batch_norm      = cfg.get('batch_norm', True),
    dropout         = cfg.get('dropout_rate', 0.2),
    final_relu      = cfg.get('final_relu', True),
    seed            = 42,
)

print("\nModel config:")
for k, v in model_cfg.items():
    print(f"  {k}: {v}")

model = KlindtModel(**model_cfg)

# ── Train ─────────────────────────────────────────────────────────────────────
lr = _get('learning_rate', 1e-2)
model = train(
    model, dataloaders,
    num_epochs        = cfg.get('num_epochs', 200),
    lr                = lr,
    device            = device,
    patience          = cfg.get('patience', 15),
    scheduler_patience= cfg.get('scheduler_patience', 5),
)

# ── Evaluate ─────────────────────────────────────────────────────────────────
val_metrics  = compute_metrics(model, dataloaders['validation'], device)
test_metrics = compute_metrics(model, dataloaders['test'], device, return_predictions=True)
print(f"\nVal  correlation: {val_metrics['mean_correlation']:.4f}")
print(f"Test correlation: {test_metrics['mean_correlation']:.4f}  "
      f"MSE: {test_metrics['mse']:.4f}")

# ── Reliability ───────────────────────────────────────────────────────────────
reliability = None
if 'responses_test_by_trial' in raw_data:
    trial_data = raw_data['responses_test_by_trial']
    if cell_ids is not None and 'all_cells' in raw_data:
        all_c = raw_data['all_cells']
        indices = np.array([all_c.index(c) for c in cell_ids])
        for ax in range(trial_data.ndim):
            if trial_data.shape[ax] == len(all_c):
                trial_data = np.take(trial_data, indices, axis=ax)
                break
    # Ensure shape [time, neurons, reps]
    if trial_data.ndim == 3 and trial_data.shape[0] == n_neurons:
        trial_data = trial_data.transpose(1, 0, 2)
    reliability, _ = bootstrap_reliability(trial_data)
    print(f"Reliability: mean={np.nanmean(reliability):.4f}")

# ── Output directory ──────────────────────────────────────────────────────────
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
output_dir = cfg.get('output_dir', os.path.join('outputs', f'run_{ts}'))
os.makedirs(output_dir, exist_ok=True)

# ── Save model + results ──────────────────────────────────────────────────────
torch.save(model.state_dict(), os.path.join(output_dir, 'model.pth'))

with open(os.path.join(output_dir, 'results.pkl'), 'wb') as f:
    pickle.dump({
        'val_metrics':   val_metrics,
        'test_metrics':  test_metrics,
        'predictions':   test_metrics['predictions'],
        'targets':       test_metrics['targets'],
        'correlations':  test_metrics['correlation_per_neuron'],
        'reliability':   reliability,
        'cell_ids':      cell_ids,
        'model_config':  model_cfg,
        'config':        cfg,
    }, f)

resolved_cfg = {**cfg, 'model_config': model_cfg, 'learning_rate': lr,
                'kernel_size': kernel_size}
with open(os.path.join(output_dir, 'config_used.yaml'), 'w') as f:
    yaml.dump(resolved_cfg, f, default_flow_style=False)

# ── Plots ─────────────────────────────────────────────────────────────────────
corr  = test_metrics['correlation_per_neuron']
preds = test_metrics['predictions']
tgts  = test_metrics['targets']

# Correlation distribution
fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(corr, bins=20, edgecolor='black', alpha=0.7)
ax.axvline(corr.mean(), color='r', linestyle='--', label=f'Mean {corr.mean():.3f}')
ax.axvline(np.median(corr), color='g', linestyle='--', label=f'Median {np.median(corr):.3f}')
ax.set_xlabel('Correlation'); ax.set_ylabel('Count'); ax.legend()
ax.set_title('Test Correlation Distribution')
fig.tight_layout()
fig.savefig(os.path.join(output_dir, 'correlation_distribution.png'), dpi=150)
plt.close(fig)

# Example predictions at 5 percentiles
sorted_idx = np.argsort(corr)
n = len(sorted_idx)
ex = [sorted_idx[0], sorted_idx[n // 4], sorted_idx[n // 2],
      sorted_idx[3 * n // 4], sorted_idx[-1]]

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
for i, ni in enumerate(ex):
    ax = axes[i]
    ax.scatter(tgts[:, ni], preds[:, ni], s=10, alpha=0.5)
    lo = min(tgts[:, ni].min(), preds[:, ni].min())
    hi = max(tgts[:, ni].max(), preds[:, ni].max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1)
    cid = cell_ids[ni] if cell_ids is not None else ni
    ax.set_title(f'Cell {cid}\nr={corr[ni]:.3f} ({[0,25,50,75,100][i]}th%)')
    ax.set_xlabel('Actual'); ax.set_ylabel('Predicted')
fig.suptitle('Example Predictions by Percentile', fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(output_dir, 'example_predictions.png'), dpi=150)
plt.close(fig)

# Correlation vs. reliability
if reliability is not None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(reliability, corr, s=30, alpha=0.7, edgecolors='black', linewidths=0.3)
    lim = max(np.nanmax(reliability), np.nanmax(corr)) + 0.05
    ax.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='Ceiling')
    ax.set_xlabel('Reliability'); ax.set_ylabel('Correlation')
    ax.set_title('Correlation vs. Reliability'); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'correlation_vs_reliability.png'), dpi=150)
    plt.close(fig)

print(f"\nAll outputs → {output_dir}")
print(f"RUN_DIR: {output_dir}")
