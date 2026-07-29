"""
Criterion #3 (spot / luminance-sign mapping) for ON/OFF channel labels, and
its agreement with criterion #2 (contrast-negation polarity index).

Channel polarity is a property of the ENCODER (Inception Conv2d_4a_3x3), not the
monkey, so this is a single computation. We:
  #2: PI_k = <act(image)> - <act(negative image)>  on natural THINGS images
  #3: LI_k = <max-resp to BRIGHT spots> - <max-resp to DARK spots>  (spots on gray)
Both thresholded by a sign-flip permutation null at the same percentile ->
ON / OFF / MIXED. We report group sizes, label agreement, the ON/OFF sign-agreement,
and corr(PI, LI). The #3 labels are saved to polarity_spot_labels.npz for training.

Usage:
    python compare_polarity_criteria.py --gpu 0
"""
import os
import argparse
import numpy as np
import torch
from torchvision import transforms

from train_encoding_cnn import (InceptionFeatureExtractor, TVSDDataset, load_tvsd_data,
                                THINGS_DIR, OUTPUT_DIR, TARGET_SIZE)
from search_klindt_readout import polarity_stats, partition   # criterion #2


@torch.no_grad()
def luminance_groups(backbone, device, grid=8, sigmas=(4.0, 8.0), amp=0.5,
                     pct=97.5, n_null=2000, seed=42, size=TARGET_SIZE):
    """Criterion #3: bright vs dark Gaussian spots on gray; LI per channel + null."""
    backbone.eval()
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    centers = np.linspace(size * 0.2, size * 0.8, grid)
    bright, dark = [], []
    for s in sigmas:
        for cy in centers:
            for cx in centers:
                blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s ** 2)))
                base = 0.5 * np.ones((size, size))
                bright.append(np.clip(base + amp * blob, 0, 1))
                dark.append(np.clip(base - amp * blob, 0, 1))

    def to_t(imgs):
        t = torch.tensor(np.stack(imgs), dtype=torch.float32).unsqueeze(1)   # [P,1,H,W] in [0,1]
        t = (t - 0.5) / 0.5                                                  # Normalize(0.5,0.5)
        return t.repeat(1, 3, 1, 1).to(device)                              # 3ch

    rb = backbone(to_t(bright)).amax(dim=(2, 3)).cpu().numpy()              # [P, C] spatial max
    rd = backbone(to_t(dark)).amax(dim=(2, 3)).cpu().numpy()
    diffs = rb - rd
    LI = diffs.mean(0)
    rng = np.random.default_rng(seed)
    null = np.empty((n_null, diffs.shape[1]))
    for i in range(n_null):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(diffs.shape[0], 1))
        null[i] = np.abs((diffs * signs).mean(0))
    tau = np.percentile(null, pct, axis=0)
    return LI, partition(LI, null, pct)


def labels_from(idx_tuple, C):
    on, off, mix = idx_tuple
    lab = np.array(['mix'] * C, dtype=object)
    lab[on] = 'on'; lab[off] = 'off'
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--layer', default='Conv2d_4a_3x3')
    ap.add_argument('--pct', type=float, default=97.5)
    ap.add_argument('--out', default=os.path.join(OUTPUT_DIR, 'klindt_vs_baseline_readout'))
    args = ap.parse_args()
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)

    backbone = InceptionFeatureExtractor(args.layer).to(device)
    C = backbone.out_channels

    # criterion #2 needs natural images (monkey-independent; use monkeyN's THINGS set)
    data = load_tvsd_data('V1', 50, monkey='monkeyN')
    tfm = transforms.Compose([transforms.Resize((TARGET_SIZE, TARGET_SIZE)), transforms.ToTensor(),
                              transforms.Normalize(mean=[0.5], std=[0.5])])
    train_ds = TVSDDataset(THINGS_DIR, data['train_responses'], data['train_paths'], tfm, 3)

    PI, null2 = polarity_stats(backbone, train_ds, device)
    g2 = partition(PI, null2, args.pct)                                # #2
    LI, g3 = luminance_groups(backbone, device, pct=args.pct)          # #3

    lab2, lab3 = labels_from(g2, C), labels_from(g3, C)
    print(f"\n#2 (negation): ON={len(g2[0])}, OFF={len(g2[1])}, MIX={len(g2[2])}")
    print(f"#3 (spots)   : ON={len(g3[0])}, OFF={len(g3[1])}, MIX={len(g3[2])}")

    agree = (lab2 == lab3).mean()
    print(f"\n3-way label agreement: {agree*100:.1f}%  ({int((lab2==lab3).sum())}/{C} channels)")

    # sign agreement among channels BOTH call on/off (ignoring mixed)
    both_pol = np.array([l2 in ('on', 'off') and l3 in ('on', 'off') for l2, l3 in zip(lab2, lab3)])
    if both_pol.sum() > 0:
        sign_agree = (lab2[both_pol] == lab3[both_pol]).mean()
        print(f"ON/OFF sign agreement (both polar, n={int(both_pol.sum())}): {sign_agree*100:.1f}%")
    print(f"corr(PI, LI) = {np.corrcoef(PI, LI)[0,1]:.3f}")

    # 3x3 confusion (#2 rows, #3 cols)
    cats = ['on', 'off', 'mix']
    print("\nconfusion (rows=#2 negation, cols=#3 spots):")
    print(f"{'':6s}" + "".join(f"{c:>7s}" for c in cats))
    for r in cats:
        row = [int(((lab2 == r) & (lab3 == c)).sum()) for c in cats]
        print(f"{r:6s}" + "".join(f"{v:7d}" for v in row))

    np.savez(os.path.join(args.out, 'polarity_spot_labels.npz'),
             on_idx=g3[0], off_idx=g3[1], mix_idx=g3[2], LI=LI)
    np.savez(os.path.join(args.out, 'polarity_negation_labels.npz'),
             on_idx=g2[0], off_idx=g2[1], mix_idx=g2[2], PI=PI)
    print(f"\nsaved #3 labels -> {os.path.join(args.out, 'polarity_spot_labels.npz')}")


if __name__ == '__main__':
    main()
