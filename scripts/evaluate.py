"""Evaluate a trained model: metrics, kernels, spatial masks, IoU, lSTA.

Usage:
    python scripts/evaluate.py --run-dir outputs/run_20250101_120000
    python scripts/evaluate.py --run-dir outputs/run_... --img-path /path/to/images --img-numbers 1 2 3 4
"""
import argparse
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from klindt import load_data, create_dataloaders, compute_metrics
from klindt.model import KlindtModel

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--run-dir',     required=True, help='Directory produced by scripts/train.py')
parser.add_argument('--output-dir',  default=None,  help='Override eval output dir (default: <run-dir>/eval)')
parser.add_argument('--img-path',    default=None,  help='Image directory for model lSTA (optional)')
parser.add_argument('--img-numbers', type=int, nargs='+', default=None)
args = parser.parse_args()

run_dir = args.run_dir

# ── Load saved run ────────────────────────────────────────────────────────────
with open(os.path.join(run_dir, 'results.pkl'), 'rb') as f:
    results = pickle.load(f)

model_cfg = results['model_config']
cell_ids  = results.get('cell_ids')
reliability = results.get('reliability')

with open(os.path.join(run_dir, 'config_used.yaml')) as f:
    cfg = yaml.safe_load(f)

output_dir = args.output_dir or os.path.join(run_dir, 'eval')
os.makedirs(output_dir, exist_ok=True)

# ── Load + reconstruct model ──────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = KlindtModel(**model_cfg)
model.load_state_dict(
    torch.load(os.path.join(run_dir, 'model.pth'), map_location='cpu', weights_only=True))
model = model.to(device)
model.eval()

# ── Recompute test metrics ────────────────────────────────────────────────────
raw_data    = load_data(cfg['data_path'])
dataloaders = create_dataloaders(raw_data, batch_size=cfg.get('batch_size', 32),
                                  cell_ids=cfg.get('cell_ids'))
test_metrics = compute_metrics(model, dataloaders['test'], device, return_predictions=True)
corr  = test_metrics['correlation_per_neuron']
preds = test_metrics['predictions']
tgts  = test_metrics['targets']
n_neurons = corr.shape[0]

print(f"Test correlation: {test_metrics['mean_correlation']:.4f}  "
      f"MSE: {test_metrics['mse']:.4f}")

# ── 1. Correlation distribution ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(corr, bins=20, edgecolor='black', alpha=0.7)
ax.axvline(corr.mean(), color='r', linestyle='--', label=f'Mean {corr.mean():.3f}')
ax.axvline(np.median(corr), color='g', linestyle='--', label=f'Median {np.median(corr):.3f}')
ax.set_xlabel('Correlation'); ax.set_ylabel('Count'); ax.legend()
ax.set_title('Test Correlation Distribution')
fig.tight_layout()
fig.savefig(os.path.join(output_dir, 'correlation_distribution.png'), dpi=150)
plt.close(fig)
print("Saved: correlation_distribution.png")

# ── 2. Correlation vs. reliability ───────────────────────────────────────────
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
    print("Saved: correlation_vs_reliability.png")

# ── 3. Kernels ────────────────────────────────────────────────────────────────
kernels = model.core.conv.weight.detach().cpu().numpy()   # [n_total, in_ch, kH, kW]
n_on, n_off, n_mixed = model.core.n_on, model.core.n_off, model.core.n_mixed
pathway_info = [('ON', n_on, 0), ('OFF', n_off, n_on), ('Mixed', n_mixed, n_on + n_off)]
n_rows = max(n_on, n_off, n_mixed, 1)
vmax = np.abs(kernels[:, 0]).max()

fig, axes = plt.subplots(n_rows, 3, figsize=(9, 3 * n_rows), squeeze=False)
for col, (name, count, start) in enumerate(pathway_info):
    for row in range(n_rows):
        ax = axes[row, col]
        if row < count:
            im = ax.imshow(kernels[start + row, 0], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
            plt.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title(f'{name} K{row}', fontsize=10)
        else:
            ax.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])
    if count > 0:
        axes[0, col].set_title(f'{name} Kernels', fontweight='bold')

fig.suptitle('Convolutional Kernels by Pathway', fontweight='bold')
fig.tight_layout()
fig.savefig(os.path.join(output_dir, 'kernels.png'), dpi=150)
plt.close(fig)
print("Saved: kernels.png")

# ── 4. Spatial masks ──────────────────────────────────────────────────────────
mask_w    = model.readout.masks.detach().cpu().numpy()   # [H*W, 3, N]
mask_size = model.readout.mask_size                      # (H, W)

masks_dir = os.path.join(output_dir, 'spatial_masks')
os.makedirs(masks_dir, exist_ok=True)

n_per_fig = 8
for start in range(0, n_neurons, n_per_fig):
    end   = min(start + n_per_fig, n_neurons)
    batch = list(range(start, end))

    fig, axes = plt.subplots(len(batch), 3, figsize=(9, 3 * len(batch)), squeeze=False)
    for row, ni in enumerate(batch):
        on_m  = mask_w[:, 0, ni].reshape(mask_size)
        off_m = mask_w[:, 1, ni].reshape(mask_size)
        mix_m = mask_w[:, 2, ni].reshape(mask_size)
        vmax_n = max(on_m.max(), off_m.max(), mix_m.max(), 1e-8)

        for col, (mask, label) in enumerate([(on_m, 'ON'), (off_m, 'OFF'), (mix_m, 'Mixed')]):
            ax = axes[row, col]
            im = ax.imshow(mask, cmap='gray', vmin=0, vmax=vmax_n)
            if row == 0:
                ax.set_title(label, fontweight='bold')
            if col == 0:
                cid = cell_ids[ni] if cell_ids is not None else ni
                ax.set_ylabel(f'Cell {cid}', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(f'Spatial Masks — neurons {start}–{end-1}', fontweight='bold')
    fig.tight_layout()
    fig.savefig(os.path.join(masks_dir, f'masks_{start:04d}_{end-1:04d}.png'), dpi=150)
    plt.close(fig)

n_figs = len(range(0, n_neurons, n_per_fig))
print(f"Saved: spatial_masks/ ({n_neurons} neurons, {n_figs} figures)")

# ── 5. IoU between ON and OFF masks ──────────────────────────────────────────
if n_on > 0 and n_off > 0:
    iou_scores = np.full(n_neurons, np.nan)

    for ni in range(n_neurons):
        on_m  = mask_w[:, 0, ni].reshape(mask_size)
        off_m = mask_w[:, 1, ni].reshape(mask_size)

        # Binarise at 20 % of each mask's peak
        on_bin  = on_m  > (0.2 * on_m.max()  if on_m.max()  > 0 else 1e8)
        off_bin = off_m > (0.2 * off_m.max() if off_m.max() > 0 else 1e8)

        union = (on_bin | off_bin).sum()
        if union > 0:
            iou_scores[ni] = (on_bin & off_bin).sum() / union

    valid = ~np.isnan(iou_scores)
    if valid.any():
        mean_iou = iou_scores[valid].mean()
        print(f"Mean IoU (ON vs OFF): {mean_iou:.4f}  ({valid.sum()} / {n_neurons} neurons)")

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(iou_scores[valid], bins=20, edgecolor='black', alpha=0.7)
        ax.axvline(mean_iou, color='r', linestyle='--', label=f'Mean {mean_iou:.3f}')
        ax.set_xlabel('IoU (ON ∩ OFF / ON ∪ OFF)')
        ax.set_ylabel('Count')
        ax.set_title('ON / OFF Mask Overlap (IoU)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, 'iou_distribution.png'), dpi=150)
        plt.close(fig)
        print("Saved: iou_distribution.png")

        with open(os.path.join(output_dir, 'iou_data.pkl'), 'wb') as f:
            pickle.dump({'iou_scores': iou_scores, 'cell_ids': cell_ids}, f)

# ── 6. Model lSTA (optional) ─────────────────────────────────────────────────
img_path    = args.img_path    or cfg.get('img_path')
img_numbers = args.img_numbers or cfg.get('img_numbers')

if img_path and img_numbers:
    import cv2
    from PIL import Image

    input_size = model_cfg['image_size']
    dmd_size   = cfg.get('dmd_size', 864)

    # Load + preprocess images
    imgs_list = []
    for n in img_numbers:
        fname = os.path.join(img_path, f'image_{n}_image.png')
        img = np.array(Image.open(fname).convert('L'), dtype=np.float32) / 255.0
        h, w = img.shape
        top, left = (h - dmd_size) // 2, (w - dmd_size) // 2
        img = img[top:top + dmd_size, left:left + dmd_size]
        img = (img - img.mean()) * 5
        img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_AREA)
        imgs_list.append(img[np.newaxis])       # [1, H, W]

    imgs_tensor = torch.from_numpy(np.array(imgs_list)).float()  # [B, 1, H, W]
    imgs_tensor.requires_grad_(True)

    # Gradient-based lSTA: one backward pass per neuron
    lsta_list = []
    for ni in range(n_neurons):
        outputs   = model(imgs_tensor)          # [B, N]
        grad_out  = torch.zeros_like(outputs)
        grad_out[:, ni] = 1.0
        grads = torch.autograd.grad(outputs, imgs_tensor,
                                     grad_outputs=grad_out,
                                     retain_graph=True,
                                     only_inputs=True)[0]   # [B, 1, H, W]
        lsta_list.append(grads.detach().cpu().numpy()[:, 0])  # [B, H, W]

    lsta_array = np.stack(lsta_list, 0)   # [N, B, H, W]
    np.save(os.path.join(output_dir, 'model_lsta.npy'), lsta_array)

    lsta_dir = os.path.join(output_dir, 'lsta')
    os.makedirs(lsta_dir, exist_ok=True)

    for ni in range(n_neurons):
        mean_lsta = lsta_array[ni].mean(0)
        vmax_l = np.abs(mean_lsta).max() * 0.5 or 1e-8
        cid = cell_ids[ni] if cell_ids is not None else ni
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(mean_lsta, cmap='RdBu_r', vmin=-vmax_l, vmax=vmax_l)
        ax.set_title(f'Cell {cid} — mean lSTA')
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(lsta_dir, f'cell_{cid}_lsta.png'), dpi=150)
        plt.close(fig)

    print(f"Saved: lsta/ ({n_neurons} neurons)")

print(f"\nEval complete → {output_dir}")
