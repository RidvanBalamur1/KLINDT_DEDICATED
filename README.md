# KLINDT_DEDICATED

A clean PyTorch implementation of a Klindt-style CNN for predicting retinal ganglion cell (RGC) responses to natural images. The model uses **dedicated ON / OFF / Mixed kernel pathways** — each pathway has its own convolutional kernels and spatial readout mask, preventing conflicting optimization pressures between pathways.

---

## Model Architecture

```
Input image  [B, 1, H, W]
     │
     ▼
 KlindtCore
  ├─ Conv2D (no padding)  →  n_on + n_off + n_mixed output channels
  │   ├─ Kernels 0 .. n_on-1          initialized positive  (ON)
  │   ├─ Kernels n_on .. n_on+n_off-1 initialized negative  (OFF)
  │   └─ Kernels n_on+n_off ..        half positive/negative (Mixed)
  ├─ ReLU
  ├─ BatchNorm2D
  └─ Dropout
     │
     ▼  [B, n_on+n_off+n_mixed, H', W']
     │
 KlindtReadout
  ├─ ON mask   [H'*W', N]  ×  ON features   →  ON contribution
  ├─ OFF mask  [H'*W', N]  ×  OFF features  →  OFF contribution
  └─ Mixed mask[H'*W', N]  ×  Mixed features → Mixed contribution
     │   (each mask routes only to its dedicated kernel group)
     ▼
  Softplus(sum + bias)   →   [B, N]  predicted firing rates
```

**Key properties:**
- Kernel polarity is an initialization bias only — kernels are unconstrained during training
- Spatial masks and readout weights are kept non-negative (abs constraint each forward pass)
- Conv kernels are L2 norm-constrained per kernel each forward pass
- Loss: Poisson negative log-likelihood + L1/smoothness regularization

---

## Project Structure

```
KLINDT_DEDICATED/
├── klindt/               # Core library (importable package)
│   ├── model.py          # KlindtCore, KlindtReadout, KlindtModel
│   ├── data.py           # load_data(), create_dataloaders()
│   ├── train.py          # train() — AdamW + ReduceLROnPlateau + early stopping
│   └── metrics.py        # correlation(), compute_metrics(), bootstrap_reliability()
├── scripts/
│   ├── search.py         # Optuna hyperparameter search → outputs/best_params.pkl
│   ├── train.py          # Train model → outputs/<run>/
│   └── evaluate.py       # Evaluate a trained run → outputs/<run>/eval/
├── configs/
│   └── default.yaml      # All configurable parameters with defaults
├── outputs/              # All run outputs land here (gitignored)
├── requirements.txt
└── README.md
```

---

## Installation

**1. Clone the repository**
```bash
git clone <repo-url>
cd KLINDT_DEDICATED
```

**2. Install PyTorch** (choose the right CUDA version from [pytorch.org](https://pytorch.org))
```bash
# CUDA 12.6
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**3. Install remaining dependencies**
```bash
pip install -r requirements.txt
```

---

## Data Format

Place your data file inside the `data/` folder (it is gitignored, so it will not be pushed to GitHub):

```bash
cp /path/to/your_experiment.pkl data/
```

Then set `data_path` in your config:

```yaml
data_path: data/your_experiment.pkl
```

The pipeline expects a `.pkl` file containing a Python dict with the following keys:

| Key | Type | Description |
|---|---|---|
| `images_train` | `np.ndarray [T, 1, H, W]` | Training images |
| `responses_train` | `np.ndarray [T, N]` | Training neural responses |
| `images_val` | `np.ndarray [T, 1, H, W]` | Validation images |
| `responses_val` | `np.ndarray [T, N]` | Validation responses |
| `images_test` | `np.ndarray [T, 1, H, W]` | Test images |
| `responses_test` | `np.ndarray [T, N]` | Test responses |
| `all_cells` | `list[int]` | Cell IDs in neuron order *(optional)* |
| `responses_test_by_trial` | `np.ndarray [T, N, reps]` | Per-trial test responses for reliability *(optional)* |

Images are normalized internally using training-set mean and std. Responses should be in spike counts or firing rates (non-negative).

---

## Usage

All scripts are driven by a YAML config file. Copy `configs/default.yaml`, set `data_path`, and adjust parameters as needed.

### Step 1 — Hyperparameter search *(optional)*

Runs an Optuna study searching over `smoothness_reg`, `center_mass_reg`, `mask_reg`, `learning_rate`, and `kernel_size`.

```bash
python scripts/search.py --config configs/default.yaml
# or override number of trials:
python scripts/search.py --config configs/default.yaml --n-trials 100
```

Saves `outputs/best_params.pkl`.

### Step 2 — Train

```bash
# Without search results (uses config values directly):
python scripts/train.py --config configs/default.yaml

# With search results (best_params overrides config for tuned keys):
python scripts/train.py --config configs/default.yaml --best-params outputs/best_params.pkl
```

Saves to `outputs/run_<timestamp>/`:
```
run_<timestamp>/
├── model.pth                    # model weights
├── results.pkl                  # metrics, predictions, cell_ids, model_config
├── config_used.yaml             # fully resolved config
├── correlation_distribution.png
├── example_predictions.png
└── correlation_vs_reliability.png  (if trial data available)
```

### Step 3 — Evaluate

```bash
# Basic evaluation (metrics, kernels, masks, IoU):
python scripts/evaluate.py --run-dir outputs/run_<timestamp>

# With lSTA computation:
python scripts/evaluate.py --run-dir outputs/run_<timestamp> \
    --img-path /path/to/images --img-numbers 1 2 3 4
```

Saves to `outputs/run_<timestamp>/eval/`:
```
eval/
├── correlation_distribution.png
├── correlation_vs_reliability.png  (if reliability available)
├── kernels.png                  # ON / OFF / Mixed kernels side by side
├── iou_distribution.png         # ON vs OFF mask overlap histogram
├── iou_data.pkl                 # raw IoU scores per neuron
├── spatial_masks/               # ON / OFF / Mixed masks, 8 neurons per figure
│   ├── masks_0000_0007.png
│   └── ...
└── lsta/                        # per-neuron mean lSTA (if --img-path provided)
    ├── cell_<id>_lsta.png
    └── ...
```

---

## Configuration Reference

All parameters in `configs/default.yaml`:

```yaml
# Data
data_path: /path/to/data.pkl     # required
# cell_ids: [1, 2, 3]           # optional: train on a subset of cells

# Model
n_on_kernels:    2               # dedicated ON kernels
n_off_kernels:   2               # dedicated OFF kernels
n_mixed_kernels: 0               # dedicated Mixed kernels (0 = disabled)
kernel_sizes:    [24]            # conv kernel size (square)
activation:      relu            # relu | elu | softplus
init_sigma:      0.28            # Gaussian init width (fraction of half-kernel)
batch_norm:      true
dropout_rate:    0.2
final_relu:      true            # softplus output nonlinearity

# Regularization
smoothness_reg:  1.0e-4          # Laplacian smoothness on kernels
center_mass_reg: 0.0             # center-of-mass penalty on kernels
mask_reg:        1.0e-4          # L1 on spatial masks
weights_reg:     1.32e-3         # L1 on readout weights

# Training
learning_rate:      0.01
num_epochs:         200
batch_size:         32
patience:           15
scheduler_patience: 5

# Search
n_trials:           50
num_epochs_search:  80

# Evaluation / lSTA
# img_path:    /path/to/images
# img_numbers: [1, 2, 3, 4]
# dmd_size:    864
```

---

## Outputs Explained

| File | Contents |
|---|---|
| `model.pth` | `state_dict` — load with `KlindtModel(**model_cfg).load_state_dict(...)` |
| `results.pkl` | Dict: `test_metrics`, `predictions`, `targets`, `correlations`, `reliability`, `cell_ids`, `model_config` |
| `config_used.yaml` | Exact config used (including resolved hyperparameters from search) |
| `iou_data.pkl` | Dict: `iou_scores [N]`, `cell_ids` — ON/OFF mask IoU per neuron |
| `model_lsta.npy` | Array `[N, n_images, H, W]` — gradient-based lSTA per neuron |
