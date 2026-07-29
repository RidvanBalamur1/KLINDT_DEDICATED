"""
Optuna hyperparameter search for the factorized readouts (single / onoff / threeway)
on frozen Inception Conv2d_4a_3x3 features, for one (area, monkey, readout).

Features are extracted ONCE and cached on the GPU; each trial trains only the
readout head -> fast. Selection metric = best validation correlation (same 90/10
seed-42 split as the trainer). Test correlation is reported, never used to select.

Hyperparameters searched (7):
    lr, weight_decay, dropout, mask_reg, weights_reg, smooth_reg
    (+ polarity_pct for readout=threeway, which sets the ON/OFF/Mixed sizes)

Outputs (to <OUTPUT_DIR>/<area>_top<N>_<layer>_<tag>_tuned_seed<seed><suffix>/):
    study.json      best params, best val corr, test corr, all-trials table
    best_model.pt   full model (backbone+tuned head) in trainer format (loadable
                    by compare_klindt_vs_baseline_readout.py)

Usage:
    python search_klindt_readout.py --area V1 --monkey monkeyN --readout onoff \
        --gpu 1 --n-trials 80
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import optuna

from train_encoding_cnn import (
    InceptionFeatureExtractor, TVSDDataset, load_tvsd_data,
    THINGS_DIR, OUTPUT_DIR, TARGET_SIZE, DEFAULT_LAYERS, correlation_metric,
)
from train_encoding_klindt_readout import (
    InceptionPreReLUExtractor,
    InceptionKlindtReadoutModel, InceptionOnOffReadoutModel, InceptionThreeWayReadoutModel,
    KlindtFactorizedReadout, KlindtOnOffReadout, KlindtThreeWayReadout,
)

TAGS = {'single': 'klindtreadout', 'onoff': 'klindtreadout_onoff', 'threeway': 'klindtreadout_threeway'}


@torch.no_grad()
def extract_features(backbone, dataset, device, batch_size=128):
    backbone.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    feats, resps = [], []
    for imgs, r in loader:
        feats.append(backbone(imgs.to(device)).cpu())
        resps.append(r)
    return torch.cat(feats), torch.cat(resps)


@torch.no_grad()
def polarity_stats(backbone, dataset, device, n_images=2000, n_null=1000, seed=42, batch_size=128):
    """Per-channel polarity index PI and a sign-flip null (for thresholding by pct)."""
    backbone.eval()
    n = min(n_images, len(dataset))
    loader = DataLoader(Subset(dataset, list(range(n))), batch_size=batch_size,
                        shuffle=False, num_workers=4)
    diffs = []
    for images, _ in loader:
        images = images.to(device)
        diffs.append((backbone(images).mean((2, 3)) - backbone(-images).mean((2, 3))).cpu())
    diffs = torch.cat(diffs).numpy()
    PI = diffs.mean(0)
    rng = np.random.default_rng(seed)
    null = np.empty((n_null, diffs.shape[1]))
    for i in range(n_null):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(diffs.shape[0], 1))
        null[i] = np.abs((diffs * signs).mean(0))
    return PI, null


def partition(PI, null, pct):
    tau = np.percentile(null, pct, axis=0)
    return (np.where(PI > tau)[0], np.where(PI < -tau)[0], np.where(np.abs(PI) <= tau)[0])


def build_head(readout, n_neurons, C, H, W, hp, groups=None):
    if readout == 'single':
        return KlindtFactorizedReadout(n_neurons, C, H, W, hp['mask_reg'], hp['weights_reg'],
                                       hp['smooth_reg'], hp['dropout'])
    if readout == 'onoff':
        return KlindtOnOffReadout(n_neurons, C, H, W, hp['mask_reg'], hp['weights_reg'],
                                  hp['smooth_reg'], hp['dropout'])
    on_idx, off_idx, mix_idx = groups
    return KlindtThreeWayReadout(n_neurons, H, W, on_idx, off_idx, mix_idx,
                                 hp['mask_reg'], hp['weights_reg'], hp['smooth_reg'], hp['dropout'])


def train_eval_head(head, Xtr, Ytr, Xva, Yva, lr, wd, epochs, patience, device,
                    batch_size=64, return_test=None):
    head = head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = Xtr.shape[0]
    best, best_state, no_imp = -1.0, None, 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            pred = head(Xtr[idx])
            loss = F.mse_loss(pred, Ytr[idx]) + head.regularizer()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            vc = correlation_metric(head(Xva), Yva).item()
        if vc > best:
            best, no_imp = vc, 0
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            no_imp += 1
            if patience > 0 and no_imp >= patience:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    test_corr = None
    if return_test is not None:
        Xte, Yte = return_test
        head.eval()
        with torch.no_grad():
            test_corr = correlation_metric(head(Xte), Yte).item()
    return head, best, test_corr


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--area', default='V1')
    p.add_argument('--monkey', default='monkeyN', choices=['monkeyN', 'monkeyF'])
    p.add_argument('--readout', required=True, choices=['single', 'onoff', 'threeway'])
    p.add_argument('--layer', default=None)
    p.add_argument('--n-neurons', type=int, default=50)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--n-trials', type=int, default=80)
    p.add_argument('--search-epochs', type=int, default=120)
    p.add_argument('--search-patience', type=int, default=20)
    p.add_argument('--final-epochs', type=int, default=200)
    p.add_argument('--final-patience', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    layer = args.layer or DEFAULT_LAYERS[args.area]
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    print(f"[search] {args.area} {args.monkey} readout={args.readout} layer={layer} gpu={args.gpu}")

    # ── Data ──
    data = load_tvsd_data(args.area, args.n_neurons, monkey=args.monkey)
    transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])])
    train_ds = TVSDDataset(THINGS_DIR, data['train_responses'], data['train_paths'], transform, 3)
    test_ds = TVSDDataset(THINGS_DIR, data['test_responses'], data['test_paths'], transform, 3)

    # ── Backbone + feature cache (pre-ReLU for onoff, post-ReLU otherwise) ──
    backbone = (InceptionPreReLUExtractor(layer) if args.readout == 'onoff'
                else InceptionFeatureExtractor(layer)).to(device)
    C, S = backbone.out_channels, backbone.out_spatial
    print(f"[search] extracting features (C={C}, S={S})...")
    Xall, Yall = extract_features(backbone, train_ds, device, batch_size=128)
    Xte, Yte = extract_features(backbone, test_ds, device, batch_size=128)

    # threeway: polarity stats once (post-ReLU backbone) -> partition per pct
    pol = None
    if args.readout == 'threeway':
        pol_PI, pol_null = polarity_stats(backbone, train_ds, device)
        pol = (pol_PI, pol_null)

    # same 90/10 split as the trainer
    n_train = int(0.9 * len(Xall))
    gen = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(Xall), generator=gen).tolist()
    tr, va = idx[:n_train], idx[n_train:]
    Xtr, Ytr = Xall[tr].to(device), Yall[tr].to(device)
    Xva, Yva = Xall[va].to(device), Yall[va].to(device)
    Xte, Yte = Xte.to(device), Yte.to(device)
    print(f"[search] train={len(tr)} val={len(va)} test={len(Yte)} | feature cache on {device}")

    def sample_hp(trial):
        hp = dict(
            lr=trial.suggest_float('lr', 1e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True),
            dropout=trial.suggest_float('dropout', 0.0, 0.5),
            mask_reg=trial.suggest_float('mask_reg', 1e-6, 1e-2, log=True),
            weights_reg=trial.suggest_float('weights_reg', 1e-5, 1e-1, log=True),
            smooth_reg=trial.suggest_float('smooth_reg', 1e-6, 1e-2, log=True),
        )
        if args.readout == 'threeway':
            hp['polarity_pct'] = trial.suggest_categorical('polarity_pct', [90.0, 95.0, 97.5, 99.0])
        return hp

    def groups_for(hp):
        if args.readout != 'threeway':
            return None
        return partition(pol[0], pol[1], hp['polarity_pct'])

    def objective(trial):
        hp = sample_hp(trial)
        head = build_head(args.readout, args.n_neurons, C, S, S, hp, groups_for(hp))
        _, best, _ = train_eval_head(head, Xtr, Ytr, Xva, Yva, hp['lr'], hp['weight_decay'],
                                     args.search_epochs, args.search_patience, device, args.batch_size)
        return best

    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
    best_hp = dict(study.best_params)
    print(f"[search] best val corr = {study.best_value:.4f}")
    print(f"[search] best params   = {best_hp}")

    # ── Retrain best config at full budget; report test; save full model ──
    groups = groups_for(best_hp)
    for k, v in dict(lr=3e-4, weight_decay=1e-4, dropout=0.25,
                     mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4).items():
        best_hp.setdefault(k, v)
    head, final_val, final_test = train_eval_head(
        build_head(args.readout, args.n_neurons, C, S, S, best_hp, groups),
        Xtr, Ytr, Xva, Yva, best_hp['lr'], best_hp['weight_decay'],
        args.final_epochs, args.final_patience, device, args.batch_size,
        return_test=(Xte, Yte))
    print(f"[search] FINAL (best config, full budget): val={final_val:.4f}  test={final_test:.4f}")

    # full model in trainer format (loadable by the comparison script)
    suffix = f"_{args.monkey}" if args.monkey != "monkeyN" else ""
    out_dir = os.path.join(OUTPUT_DIR,
                           f"{args.area}_top{args.n_neurons}_{layer}_{TAGS[args.readout]}_tuned_seed{args.seed}{suffix}")
    os.makedirs(out_dir, exist_ok=True)

    if args.readout == 'threeway':
        on_idx, off_idx, mix_idx = groups
        full = InceptionThreeWayReadoutModel(args.n_neurons, layer, on_idx, off_idx, mix_idx,
                                             dropout=best_hp['dropout'], mask_reg=best_hp['mask_reg'],
                                             weights_reg=best_hp['weights_reg'], smooth_reg=best_hp['smooth_reg'])
    elif args.readout == 'onoff':
        full = InceptionOnOffReadoutModel(args.n_neurons, layer, dropout=best_hp['dropout'],
                                          mask_reg=best_hp['mask_reg'], weights_reg=best_hp['weights_reg'],
                                          smooth_reg=best_hp['smooth_reg'])
    else:
        full = InceptionKlindtReadoutModel(args.n_neurons, layer, dropout=best_hp['dropout'],
                                           mask_reg=best_hp['mask_reg'], weights_reg=best_hp['weights_reg'],
                                           smooth_reg=best_hp['smooth_reg'])
    full.readout.load_state_dict(head.state_dict())

    cfg = {'area': args.area, 'n_neurons': args.n_neurons, 'layer_name': layer,
           'backbone': 'inception', 'readout_kind': args.readout, 'monkey': args.monkey,
           'neuron_indices': data['neuron_indices'], 'oracle': data['oracle'], 'seed': args.seed,
           'tuned': True, **{k: best_hp[k] for k in ['lr', 'weight_decay', 'dropout',
                                                     'mask_reg', 'weights_reg', 'smooth_reg']}}
    if args.readout == 'threeway':
        cfg.update({'on_idx': groups[0].tolist(), 'off_idx': groups[1].tolist(),
                    'mix_idx': groups[2].tolist(), 'polarity_pct': best_hp['polarity_pct']})
    torch.save({'model_state_dict': full.state_dict(), 'config': cfg,
                'val_corr': final_val, 'test_corr': final_test}, os.path.join(out_dir, 'best_model.pt'))

    df = study.trials_dataframe().sort_values('value', ascending=False)
    with open(os.path.join(out_dir, 'study.json'), 'w') as f:
        json.dump({'area': args.area, 'monkey': args.monkey, 'readout': args.readout,
                   'n_trials': args.n_trials, 'best_val_corr': study.best_value,
                   'best_params': study.best_params, 'final_val_corr': final_val,
                   'final_test_corr': final_test,
                   'top10_trials': df.head(10).to_dict('records')}, f, indent=2, default=str)
    print(f"[search] saved -> {out_dir}")


if __name__ == '__main__':
    main()
