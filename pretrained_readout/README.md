# Dedicated readouts on a *frozen pretrained* encoder — macaque V1

This directory extends the `KLINDT_DEDICATED` idea on `main` (dedicated
ON/OFF/Mixed pathways, each with its own readout mask, on a small CNN trained
from scratch on RGC data) to a different regime:

> **the feature extractor is a frozen ImageNet-pretrained InceptionV3, and the
> target is macaque V1 multi-unit activity (TVSD / THINGS, monkeys N and F).**

The question is whether the dedicated-pathway readout still buys anything once
the core is not learned and not polarity-structured. Short answer: **no — the
ON/OFF split hurts. But the factorized mask, which is the other half of the
Klindt readout, clearly helps.** Numbers in §4.

Everything here is self-contained: it does not import from `klindt/` on `main`,
and nothing on `main` is modified by this branch.

---

## 1. What changed relative to `main`

| | `main` (KLINDT_DEDICATED) | this directory |
|---|---|---|
| Core / features | 1 conv layer trained from scratch, ON/OFF/Mixed kernels | **frozen** InceptionV3 `Conv2d_4a_3x3` → 192 ch × 12 × 12 |
| Data | RGC responses, natural images | **macaque V1** normMUA (TVSD/THINGS), monkey N and F, top-50 neurons by oracle |
| Target statistics | spike counts | **z-scored normMUA — roughly half the values are negative** |
| Loss / output | Poisson NLL + softplus | **MSE + linear output.** Poisson/softplus is invalid on z-scored data |
| Feature weights | non-negative | **signed.** A frozen post-ReLU encoder has no OFF channels, so suppression has to be carried by negative readout weights |
| Spatial mask | non-negative, L1 | non-negative, L1 **+ Laplacian smoothness** on the feature grid |
| Pathway polarity | designed in via kernel *initialisation* | cannot be — must be *recovered* from the frozen encoder (§2) |
| Compared against | — | isotropic **Gaussian-point readout** (Papale et al. 2025 style), everything else held fixed |

## 2. The three readout heads

All live in `train_encoding_klindt_readout.py`, selected with `--readout`.

**`single`** — `KlindtFactorizedReadout`. One non-negative L1+smooth spatial mask
per neuron ("where") × signed weights over the 192 channels ("what"). No
polarity split. This is the plain factorized readout and the ablation that
isolates the mask from the pathway idea.

**`onoff`** — criterion #1, *pre-ReLU half-wave split*. Tap Inception **before**
the ReLU and build `ON = relu(z)`, `OFF = relu(-z)`. Each pathway gets its own
non-negative mask and non-negative weights, exactly as on `main`.
(`InceptionPreReLUExtractor` + `InceptionOnOffReadoutModel`.)

**`threeway`** — criterion #2, *contrast-negation polarity index*. Present each
image and its contrast negation, compute a per-channel polarity index `PI_k`,
threshold it against a sign-flip null, and partition the 192 channels into
ON / OFF / Mixed (≈ 70 / 69 / 53). ON and OFF are non-negative and additive,
Mixed is signed. This is the closest analogue of the `main` architecture.
(`InceptionThreeWayReadoutModel`; the partition itself is `polarity_stats()` /
`partition()` in `search_klindt_readout.py`.)

`compare_polarity_criteria.py` checks how much the two criteria agree on the
channel labelling.

## 3. Data you need — **this is the one thing not in the repo**

Neither dataset is redistributable, so both have to be downloaded:

1. **TVSD** (Papale, Wang, Self & Roelfsema — *Neuron*), from
   <https://gin.g-node.org/paolo_papale/TVSD>. You only need three files:

   | file | size | needed for |
   |---|---|---|
   | `monkeyN_THINGS_normMUA.mat` | 203 MB | responses, oracle, and `test_MUA_reps` (noise ceiling) |
   | `monkeyF_THINGS_normMUA.mat` | 203 MB | same, second monkey |
   | `things_imgs.mat` | 33 MB | maps stimuli → image filenames |

   **You do not need `THINGS_MUA_trials_*.mat` (≈ 58 GB each).** The noise
   ceiling is computed from `test_MUA_reps` inside the normMUA file.

2. **THINGS images** (Hebart et al.), from <https://things-initiative.org>
   — ~4.9 GB, 26k JPEGs, the `object_images/` tree referenced by
   `things_imgs.mat`.

Then point the code at them (no file editing needed):

```bash
export TVSD_DIR=/path/to/tvsd                              # the three .mat files
export THINGS_DIR=/path/to/things_images/object_images     # the JPEGs
export ENCODING_OUTPUT_DIR=$PWD/runs                       # where results go
```

All paths are defined in `paths.py`; those three environment variables override
them. Anything missing fails immediately with a message naming the file, rather
than a deep h5py traceback.

Pretrained InceptionV3 weights are downloaded automatically by torchvision on
first run (~100 MB) — nothing to do.

## 4. Results (already in `results/`, no need to rerun)

Mean test correlation, V1, top-50 neurons. Noise ceiling 0.997 (N) / 0.996 (F).

| readout | monkey N matched / tuned | monkey F matched / tuned |
|---|---|---|
| Gaussian point (baseline) | 0.746 / — | 0.745 / — |
| **`single` (factorized)** | **0.752 / 0.766** | **0.751 / 0.772** |
| `onoff` (criterion #1) | 0.724 / 0.748 | 0.727 / 0.756 |
| `threeway` (criterion #2) | 0.720 / 0.746 | 0.724 / 0.744 |

*matched* = identical hyperparameters across readouts. *tuned* = best of a
300-trial Optuna search over 7 hyperparameters (lr, weight_decay, dropout,
mask_reg, weights_reg, smooth_reg, + polarity_pct for `threeway`).

Reading: the ranking is the same matched and tuned, and the same in both
monkeys, so it is not a hyperparameter artefact. **Splitting ON/OFF explicitly
costs ~0.02–0.03 correlation on a frozen deep encoder** — polarity is already
distributed across the 192 pretrained channels, so an explicit split only adds
constraints and parameters. What does transfer from `main` is the *factorized
mask*: a full non-negative L1+smooth spatial profile, which can be elongated,
oriented or multi-lobed, beats the single isotropic Gaussian blob on both
monkeys and reaches ~77% of the noise ceiling.

Files: `results/summary_V1.json` (per-neuron correlations),
`results/hpsearch_summary_V1.json` (matched vs tuned + best params),
`results/polarity_*_labels.npz` (criterion #2 channel labels),
`results/figures/compare_V1_monkey{N,F}.{png,pdf}`.

## 5. Trained models — **included**

`checkpoints/` holds all 16 V1 runs (13 MB total): every readout × {matched,
tuned} × {monkey N, monkey F}, plus the Gaussian baseline
(`V1_top50_Conv2d_4a_3x3_seed42*`). Each directory has `best_model.pt` and
`study.json`.

These are readout heads only — the Inception backbone is frozen and comes from
torchvision, so it is not stored. You can load a checkpoint and inspect the
learned spatial masks and feature weights **without the TVSD data**; you only
need the data to re-evaluate or retrain.

To re-evaluate the shipped models instead of retraining, point the output
directory at them — the comparison script looks up runs by name inside it:

```bash
ENCODING_OUTPUT_DIR=$PWD/checkpoints \
python compare_klindt_vs_baseline_readout.py --area V1 --monkeys monkeyN monkeyF --gpu 0
```

## 6. Running it

```bash
pip install -r requirements.txt
cd pretrained_readout

# train one readout for one monkey (~1-2 h on one GPU, most of it the
# one-time Inception feature extraction over 22k images)
python train_encoding_klindt_readout.py --area V1 --monkey monkeyN \
       --readout single --gpu 0 --epochs 200 --patience 30

# 4-way comparison on the test set + noise ceiling  (needs the 4 runs trained)
python compare_klindt_vs_baseline_readout.py --area V1 --monkeys monkeyN monkeyF --gpu 0

# hyperparameter search
python search_klindt_readout.py --area V1 --monkey monkeyN --readout single --n-trials 300
python aggregate_hp_search.py --area V1

# the two drivers actually used (override PY=... to pick an interpreter)
bash drivers/run_threeway_pipeline.sh
bash drivers/run_hp_search_overnight.sh
```

The Gaussian baseline is trained with `train_encoding_cnn.py`
(`--backbone inception`), which also contains the shared data loading, the
TVSD dataset, feature caching, and a from-scratch Klindt-2017 CNN backbone
(`--backbone klindt`) and a ResNet50 backbone (`--backbone resnet50`).

⚠️ Note: ResNet50 is only wired to the **Gaussian** readout. The three
factorized/dedicated heads are Inception-only. Porting them to ResNet50 means
swapping `InceptionFeatureExtractor` for `ResNetFeatureExtractor` and updating
the `C, H, W` the readout is built with — the readout classes themselves are
shape-agnostic.

## 7. Not included

The G(x)/Fisher-geometry analysis that was run downstream of the from-scratch
Klindt CNN (`compute_klindt_fisher_eigvecs.py`, `plot_klindt_fisher_figures.py`)
is left out: it imports from an unrelated diffusion-model project and would
break the self-containedness of this directory. Happy to send it separately if
it is of interest.
