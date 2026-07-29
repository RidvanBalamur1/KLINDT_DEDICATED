"""
Head-to-head comparison of readouts on the SAME frozen Inception Conv2d_4a_3x3
encoder, predicting V1 (top-50) responses for monkey N and/or F. All models are
evaluated on the SAME 100-image test set, identically.

Models (each loaded if its checkpoint exists):
  * Gaussian (baseline) : single isotropic Gaussian pool + dense signed weights
                          -> V1_top50_Conv2d_4a_3x3_seed42{,_monkeyF}     (the
                          previously trained readout you pointed to)
  * Factorized single   : one non-neg L1 spatial mask + signed weights
                          -> V1_top50_Conv2d_4a_3x3_klindtreadout_seed42{,_F}
  * Factorized ON/OFF    : two-pathway, pre-ReLU half-wave-rectification split
                          (criterion #1); separate ON/OFF masks, non-neg weights
                          -> V1_top50_Conv2d_4a_3x3_klindtreadout_onoff_seed42{,_F}

A per-neuron noise ceiling is estimated from the 30 test repetitions
(test_MUA_reps) so correlations can be read relative to the achievable maximum.

Usage:
    python compare_klindt_vs_baseline_readout.py --area V1 --monkeys monkeyN monkeyF --gpu 1
"""
import os
import argparse
import json
import numpy as np
import h5py
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from train_encoding_cnn import (
    InceptionEncodingModel,
    TVSDDataset,
    load_tvsd_data,
    THINGS_DIR,
    TVSD_DIR,
    OUTPUT_DIR,
    TARGET_SIZE,
    AREA_MAP_MONKEY_N,
    AREA_MAP_MONKEY_F,
)
from train_encoding_klindt_readout import (
    InceptionKlindtReadoutModel,
    InceptionOnOffReadoutModel,
    InceptionThreeWayReadoutModel,
)


def per_neuron_corr(pred, tgt):
    pred = np.asarray(pred); tgt = np.asarray(tgt)
    return np.array([np.corrcoef(pred[:, i], tgt[:, i])[0, 1] for i in range(pred.shape[1])])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, tgts = [], []
    for imgs, resp in loader:
        preds.append(model(imgs.to(device)).cpu())
        tgts.append(resp)
    return torch.cat(preds).numpy(), torch.cat(tgts).numpy()


def noise_ceiling(area, monkey, neuron_indices):
    """Per-neuron split-half reliability (Spearman-Brown corrected to all reps),
    expressed as the ceiling on Pearson r against the test mean (~sqrt(reliab))."""
    mat = os.path.join(TVSD_DIR, f"{monkey}_THINGS_normMUA.mat")
    with h5py.File(mat, 'r') as f:
        reps = np.asarray(f['test_MUA_reps'][:])      # ~(30, 100, 1024)
    if reps.shape != (30, 100, 1024):
        order = sorted(range(3), key=lambda a: {30: 0, 100: 1, 1024: 2}.get(reps.shape[a], 9))
        reps = np.transpose(reps, order)
    start, end = (AREA_MAP_MONKEY_F if monkey == "monkeyF" else AREA_MAP_MONKEY_N)[area]
    reps = reps[:, :, start:end][:, :, neuron_indices]   # [reps, imgs, N]
    n_reps, _, N = reps.shape
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(200):
        idx1 = rng.choice(n_reps, n_reps // 2, replace=False)
        idx2 = np.setdiff1d(np.arange(n_reps), idx1)
        m1, m2 = reps[idx1].mean(0), reps[idx2].mean(0)
        r = np.array([np.corrcoef(m1[:, i], m2[:, i])[0, 1] for i in range(N)])
        runs.append(2 * r / (1 + r))                      # Spearman-Brown
    reliab = np.nanmean(np.array(runs), 0)
    return np.sqrt(np.clip(reliab, 0, 1))


# (label, dir-tag, loader-fn) for each model. loader-fn(ckpt, n_neurons, layer, device).
def _load_gaussian(ckpt, n_neurons, layer, device):
    m = InceptionEncodingModel(n_neurons=n_neurons, layer_name=layer).to(device)
    m.load_state_dict(torch.load(ckpt, weights_only=False)['model_state_dict'])
    return m


def _load_factorized(cls):
    def _f(ckpt, n_neurons, layer, device):
        d = torch.load(ckpt, weights_only=False)
        c = d['config']
        m = cls(n_neurons=n_neurons, layer_name=layer,
                dropout=c.get('dropout', 0.25), mask_reg=c.get('mask_reg', 1e-4),
                weights_reg=c.get('weights_reg', 1e-3), smooth_reg=c.get('smooth_reg', 1e-4)).to(device)
        m.load_state_dict(d['model_state_dict'])
        return m
    return _f


def _load_threeway(ckpt, n_neurons, layer, device):
    d = torch.load(ckpt, weights_only=False)
    c = d['config']
    m = InceptionThreeWayReadoutModel(
        n_neurons=n_neurons, layer_name=layer,
        on_idx=c['on_idx'], off_idx=c['off_idx'], mix_idx=c['mix_idx'],
        dropout=c.get('dropout', 0.25), mask_reg=c.get('mask_reg', 1e-4),
        weights_reg=c.get('weights_reg', 1e-3), smooth_reg=c.get('smooth_reg', 1e-4)).to(device)
    m.load_state_dict(d['model_state_dict'])
    return m


MODELS = [
    ('Gaussian (baseline)',  '',                       _load_gaussian),
    ('Factorized single',    'klindtreadout',          _load_factorized(InceptionKlindtReadoutModel)),
    ('Factorized ON/OFF',     'klindtreadout_onoff',    _load_factorized(InceptionOnOffReadoutModel)),
    ('ON/OFF/Mixed (#2)',     'klindtreadout_threeway', _load_threeway),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--area', type=str, default='V1')
    parser.add_argument('--n-neurons', type=int, default=50)
    parser.add_argument('--layer', type=str, default='Conv2d_4a_3x3')
    parser.add_argument('--monkeys', type=str, nargs='+', default=['monkeyN', 'monkeyF'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--out-dir', type=str,
                        default=os.path.join(OUTPUT_DIR, 'klindt_vs_baseline_readout'))
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)
    transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    summary = {}
    for monkey in args.monkeys:
        suffix = f"_{monkey}" if monkey != "monkeyN" else ""

        def dir_for(tag):
            name = f"{args.area}_top{args.n_neurons}_{args.layer}"
            name += f"_{tag}" if tag else ""
            return os.path.join(OUTPUT_DIR, f"{name}_seed{args.seed}{suffix}")

        print(f"\n===== {args.area} {monkey} =====")
        data = load_tvsd_data(args.area, args.n_neurons, monkey=monkey)
        neuron_indices = data['neuron_indices']
        test_ds = TVSDDataset(THINGS_DIR, data['test_responses'], data['test_paths'],
                              transform, input_channels=3)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

        corrs, targets_ref = {}, None
        for label, tag, loader_fn in MODELS:
            ckpt = os.path.join(dir_for(tag), 'best_model.pt')
            if not os.path.exists(ckpt):
                print(f"  [skip] {label}: no checkpoint at {ckpt}")
                continue
            model = loader_fn(ckpt, args.n_neurons, args.layer, device)
            pred, tgt = predict(model, test_loader, device)
            if targets_ref is None:
                targets_ref = tgt
            else:
                assert np.allclose(targets_ref, tgt), f"target mismatch for {label}!"
            corrs[label] = per_neuron_corr(pred, tgt)
            print(f"  {label:22s}: mean r = {np.nanmean(corrs[label]):.4f}, "
                  f"median = {np.nanmedian(corrs[label]):.4f}")

        if not corrs:
            print(f"  no models found for {monkey}, skipping.")
            continue

        ceil = noise_ceiling(args.area, monkey, neuron_indices)
        print(f"  noise ceiling (corr) : mean = {np.nanmean(ceil):.4f}")

        base_label = 'Gaussian (baseline)'
        if base_label in corrs:
            for label, c in corrs.items():
                if label == base_label:
                    continue
                delta = c - corrs[base_label]
                print(f"    {label} vs baseline: dmean={np.nanmean(delta):+.4f}, "
                      f"won {int((delta > 0).sum())}/{args.n_neurons}")

        summary[monkey] = {
            'ceiling_corr_mean': float(np.nanmean(ceil)),
            'neuron_indices': np.asarray(neuron_indices).tolist(),
            'models': {label: {
                'mean': float(np.nanmean(c)),
                'median': float(np.nanmedian(c)),
                'per_neuron': c.tolist(),
            } for label, c in corrs.items()},
            'ceiling_per_neuron': ceil.tolist(),
        }

        # ── Figure: scatter (baseline vs ON/OFF) + bars over all models ──
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
        ax = axes[0]
        target_label = next((l for l in ['ON/OFF/Mixed (#2)', 'Factorized ON/OFF', 'Factorized single']
                             if l in corrs), None)
        if base_label in corrs and target_label:
            b, k = corrs[base_label], corrs[target_label]
            sc = ax.scatter(b, k, c=ceil, cmap='viridis', s=45, edgecolors='k', linewidths=0.3)
            lim = [min(b.min(), k.min()) - 0.03, max(b.max(), k.max()) + 0.03]
            ax.plot(lim, lim, 'k--', alpha=0.6, label='y = x')
            ax.set_xlim(lim); ax.set_ylim(lim)
            ax.set_xlabel(f'{base_label}  (test r)')
            ax.set_ylabel(f'{target_label}  (test r)')
            ax.set_title(f'{args.area} {monkey}: per-neuron test r '
                         f'(Δ={np.nanmean(k - b):+.3f}, win {int((k > b).sum())}/{args.n_neurons})')
            cb = fig.colorbar(sc, ax=ax); cb.set_label('noise ceiling (corr)')
            ax.legend(loc='upper left')

        ax = axes[1]
        labels = list(corrs.keys())
        means = [np.nanmean(corrs[l]) for l in labels]
        meds = [np.nanmedian(corrs[l]) for l in labels]
        xpos = np.arange(len(labels) + 1)
        all_means = means + [np.nanmean(ceil)]
        all_meds = meds + [np.nanmedian(ceil)]
        ax.bar(xpos - 0.18, all_means, width=0.36, label='mean', alpha=0.85)
        ax.bar(xpos + 0.18, all_meds, width=0.36, label='median', alpha=0.85)
        ax.set_xticks(xpos)
        ax.set_xticklabels([l.replace(' ', '\n') for l in labels] + ['Noise\nceiling'], fontsize=8)
        ax.set_ylabel('Test Pearson r')
        ax.set_title(f'{args.area} {monkey}: summary')
        for i, v in enumerate(all_means):
            ax.text(i - 0.18, v + 0.005, f'{v:.3f}', ha='center', fontsize=7)
        ax.legend()
        plt.tight_layout()
        figp = os.path.join(args.out_dir, f'compare_{args.area}_{monkey}.pdf')
        plt.savefig(figp, dpi=150); plt.savefig(figp.replace('.pdf', '.png'), dpi=150)
        plt.close()
        print(f"  figure -> {figp}")

    with open(os.path.join(args.out_dir, f'summary_{args.area}.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary -> {os.path.join(args.out_dir, f'summary_{args.area}.json')}")

    if summary:
        all_labels = []
        for s in summary.values():
            for l in s['models']:
                if l not in all_labels:
                    all_labels.append(l)
        print("\n==================== SUMMARY (mean test r) ====================")
        header = f"{'monkey':10s}" + "".join(f"{l[:18]:>20s}" for l in all_labels) + f"{'ceiling':>10s}"
        print(header)
        for m, s in summary.items():
            row = f"{m:10s}"
            for l in all_labels:
                row += f"{s['models'][l]['mean']:>20.4f}" if l in s['models'] else f"{'-':>20s}"
            row += f"{s['ceiling_corr_mean']:>10.4f}"
            print(row)


if __name__ == '__main__':
    main()
