"""
Train a Klindt-style FACTORIZED ("what-where") readout on top of a FROZEN
pretrained ImageNet encoder (InceptionV3), to predict macaque V1 responses
(TVSD / THINGS, normalized MUA).

This is the head-to-head counterpart to the existing baseline in
`train_encoding_cnn.py`, whose readout is a single isotropic Gaussian pool
(`InceptionEncodingModel`). Here we swap ONLY the readout head for the Klindt
2017 factorized readout, adapted to this data/encoder:

  * spatial mask : per-neuron full non-negative, L1-sparse + Laplacian-smooth
                   spatial profile over the feature grid  ("where" the RF is).
                   This is the genuine Klindt improvement over the single
                   Gaussian blob — it can be elongated / oriented / multi-lobed.
  * feature wts  : per-neuron SIGNED, L1-sparse weight over the C channels
                   ("what" features drive it). Signed (not >=0 as in vanilla
                   Klindt) because a frozen Inception encoder has no ON/OFF
                   pathways and its features are post-ReLU (ON-only), so
                   suppression must be carried by negative readout weights.
  * output       : LINEAR + bias, trained with MSE — matching the baseline,
                   because the responses are z-scored normMUA (~half negative),
                   NOT spike counts, so Poisson + softplus do not apply.

Everything else (frozen Inception Conv2d_4a_3x3 backbone, 64x64 grayscale->3ch
inputs, top-N-by-oracle neuron selection, 90/10 train/val split with the same
seed, feature caching, AdamW + cosine, best-by-val-correlation, save format)
mirrors the baseline so the comparison isolates the readout head.

Usage:
    python train_encoding_klindt_readout.py --area V1 --monkey monkeyN --gpu 0
    python train_encoding_klindt_readout.py --area V1 --monkey monkeyF --gpu 0
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reuse backbone, dataset, data loading and helpers from the baseline pipeline.
from train_encoding_cnn import (
    InceptionFeatureExtractor,
    TVSDDataset,
    load_tvsd_data,
    preextract_features,
    correlation_metric,
    CachedFeatureDataset,
    THINGS_DIR,
    OUTPUT_DIR,
    TARGET_SIZE,
    DEFAULT_LAYERS,
)


# ── Klindt factorized readout (adapted: signed weights, linear output) ──
class KlindtFactorizedReadout(nn.Module):
    """Per-neuron factorized 'what-where' readout (Klindt et al. 2017).

    pooled[b,n,c] = sum_p  features[b,c,p] * mask[n,p]          # 'where'
    out[b,n]      = sum_c  pooled[b,n,c]  * feat_w[n,c] + bias  # 'what'

    Constraints / regularizers (applied to the head only):
      * mask >= 0           (abs() each forward, like vanilla Klindt)
      * L1 on mask          (mask_reg)   -> sparse, compact RFs
      * Laplacian smoothness on mask (smooth_reg) -> spatially coherent RFs
      * L1 on feature wts   (weights_reg) -> sparse feature selection
    """

    def __init__(self, n_neurons, C, H, W,
                 mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4, dropout=0.25):
        super().__init__()
        self.n_neurons = n_neurons
        self.C = C
        self.H = H
        self.W = W
        self.mask_reg = mask_reg
        self.weights_reg = weights_reg
        self.smooth_reg = smooth_reg

        # Non-negative spatial mask (init small positive), signed feature weights.
        self.spatial_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, H * W))))
        self.feature_weights = nn.Parameter(torch.normal(0, 0.01, (n_neurons, C)))
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)

        lap = torch.tensor([[0.25, 0.5, 0.25],
                            [0.5, -3.0, 0.5],
                            [0.25, 0.5, 0.25]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('lap', lap)

    def _apply_constraints(self):
        with torch.no_grad():
            self.spatial_mask.data.abs_()      # keep mask non-negative

    def forward(self, features):
        # features: [B, C, H, W]
        self._apply_constraints()
        x = self.dropout(features)
        B = x.shape[0]
        feat = x.reshape(B, self.C, self.H * self.W)               # [B, C, P]
        pooled = torch.einsum('bcp,np->bnc', feat, self.spatial_mask)  # [B, N, C]
        out = (pooled * self.feature_weights.unsqueeze(0)).sum(-1) + self.bias
        return out                                                 # [B, N]

    def regularizer(self):
        reg = self.mask_reg * self.spatial_mask.abs().sum(1).mean()
        reg = reg + self.weights_reg * self.feature_weights.abs().sum(1).mean()
        if self.smooth_reg > 0:
            m = self.spatial_mask.reshape(self.n_neurons, 1, self.H, self.W)
            m_pad = F.pad(m, (1, 1, 1, 1))
            lap_m = F.conv2d(m_pad, self.lap)
            reg = reg + self.smooth_reg * (
                lap_m.pow(2).sum((1, 2, 3)) / (m.pow(2).sum((1, 2, 3)) + 1e-8)
            ).mean()
        return reg


class InceptionKlindtReadoutModel(nn.Module):
    """Frozen Inception backbone + Klindt factorized readout."""

    def __init__(self, n_neurons, layer_name="Conv2d_4a_3x3", dropout=0.25,
                 mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = InceptionFeatureExtractor(layer_name)
        C = self.backbone.out_channels
        S = self.backbone.out_spatial
        self.readout = KlindtFactorizedReadout(
            n_neurons, C, S, S,
            mask_reg=mask_reg, weights_reg=weights_reg,
            smooth_reg=smooth_reg, dropout=dropout,
        )

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.readout(features)

    def regularizer(self):
        return self.readout.regularizer()


# ── Pre-ReLU extractor + two-pathway ON/OFF readout (criterion #1) ──
class InceptionPreReLUExtractor(nn.Module):
    """Frozen Inception up to `layer_name`, returning the PRE-ReLU (signed)
    activation z = BN(conv(x)) of that layer.

    Criterion #1 for ON/OFF: the layer is Conv->BN->ReLU, so the network keeps
    only ON = relu(z) and discards the negative half. We return the signed z;
    the readout forms ON = relu(z) and OFF = relu(-z) (z = ON - OFF), i.e. the
    retinal half-wave-rectification split applied to every kernel.

    Only valid for BasicConv2d layers (Conv2d_*), which have .conv and .bn.
    """

    def __init__(self, layer_name="Conv2d_4a_3x3"):
        super().__init__()
        base = InceptionFeatureExtractor(layer_name)   # builds + freezes backbone
        self.features = base.features
        self.layer_name = layer_name
        self.out_channels = base.out_channels
        self.out_spatial = base.out_spatial
        target = getattr(self.features, layer_name)
        if not (hasattr(target, 'conv') and hasattr(target, 'bn')):
            raise ValueError(
                f"Pre-ReLU ON/OFF split requires a BasicConv2d layer (Conv2d_*); "
                f"'{layer_name}' is {type(target).__name__}.")

    def forward(self, x):
        # Apply modules in order; at the target, return BN(conv(x)) BEFORE its
        # (in-place) ReLU. This sidesteps the in-place mutation cleanly.
        for name, mod in self.features.named_children():
            if name == self.layer_name:
                return mod.bn(mod.conv(x))
            x = mod(x)
        raise RuntimeError(f"layer '{self.layer_name}' not found in features")


class KlindtOnOffReadout(nn.Module):
    """Two-pathway ON/OFF factorized readout (Mixed dropped).

    Input z: signed pre-ReLU features [B, C, H, W]. We split:
        ON  = relu(z)      OFF = relu(-z)
    Each neuron has a SEPARATE non-negative spatial mask + non-negative feature
    weights per pathway (sign carried by the pathway, as in vanilla Klindt):
        out = (ON  pooled by on_mask)  . on_w
            - (OFF pooled by off_mask) . off_w  +  bias
    Separate masks let the excitatory (ON) and suppressive (OFF) subfields sit
    at different locations (push-pull). Linear output -> MSE (z-scored MUA).
    """

    def __init__(self, n_neurons, C, H, W,
                 mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4, dropout=0.25):
        super().__init__()
        self.n_neurons = n_neurons
        self.C, self.H, self.W = C, H, W
        self.mask_reg = mask_reg
        self.weights_reg = weights_reg
        self.smooth_reg = smooth_reg

        self.on_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, H * W))))
        self.off_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, H * W))))
        self.on_w = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, C))))
        self.off_w = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, C))))
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)

        lap = torch.tensor([[0.25, 0.5, 0.25],
                            [0.5, -3.0, 0.5],
                            [0.25, 0.5, 0.25]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('lap', lap)

    def _apply_constraints(self):
        with torch.no_grad():
            self.on_mask.data.abs_()
            self.off_mask.data.abs_()
            self.on_w.data.abs_()
            self.off_w.data.abs_()

    def forward(self, z):
        # z: [B, C, H, W] signed pre-ReLU
        self._apply_constraints()
        z = self.dropout(z)
        on = F.relu(z)
        off = F.relu(-z)
        B = z.shape[0]
        on = on.reshape(B, self.C, self.H * self.W)
        off = off.reshape(B, self.C, self.H * self.W)
        on_pool = torch.einsum('bcp,np->bnc', on, self.on_mask)
        off_pool = torch.einsum('bcp,np->bnc', off, self.off_mask)
        on_contrib = (on_pool * self.on_w.unsqueeze(0)).sum(-1)
        off_contrib = (off_pool * self.off_w.unsqueeze(0)).sum(-1)
        return on_contrib - off_contrib + self.bias

    def _smooth(self, mask):
        m = mask.reshape(self.n_neurons, 1, self.H, self.W)
        m_pad = F.pad(m, (1, 1, 1, 1))
        lap_m = F.conv2d(m_pad, self.lap)
        return (lap_m.pow(2).sum((1, 2, 3)) / (m.pow(2).sum((1, 2, 3)) + 1e-8)).mean()

    def regularizer(self):
        reg = self.mask_reg * (self.on_mask.abs().sum(1).mean() + self.off_mask.abs().sum(1).mean())
        reg = reg + self.weights_reg * (self.on_w.abs().sum(1).mean() + self.off_w.abs().sum(1).mean())
        if self.smooth_reg > 0:
            reg = reg + self.smooth_reg * (self._smooth(self.on_mask) + self._smooth(self.off_mask))
        return reg


class InceptionOnOffReadoutModel(nn.Module):
    """Frozen Inception (pre-ReLU) backbone + two-pathway ON/OFF readout."""

    def __init__(self, n_neurons, layer_name="Conv2d_4a_3x3", dropout=0.25,
                 mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = InceptionPreReLUExtractor(layer_name)
        C = self.backbone.out_channels
        S = self.backbone.out_spatial
        self.readout = KlindtOnOffReadout(
            n_neurons, C, S, S,
            mask_reg=mask_reg, weights_reg=weights_reg,
            smooth_reg=smooth_reg, dropout=dropout,
        )

    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.readout(z)

    def regularizer(self):
        return self.readout.regularizer()


# ── Criterion #2: contrast-negation polarity index -> ON/OFF/Mixed partition ──
@torch.no_grad()
def compute_polarity_groups(backbone, dataset, device, n_images=2000, n_null=1000,
                            pct=97.5, batch_size=64, seed=42):
    """Partition the post-ReLU feature channels into ON / OFF / MIXED groups.

    For each channel k: PI_k = <act on image> - <act on contrast-negated image>,
    spatially & image averaged (images are in [-1,1] after Normalize(0.5,0.5), so
    the photometric negative is simply -image). ON if PI>0, OFF if PI<0.

    Significance via a sign-flip permutation null: per-image differences have
    their signs randomly flipped; tau = `pct` percentile of |null PI| per channel.
        PI_k >  tau_k -> ON      PI_k < -tau_k -> OFF      else -> MIXED
    """
    backbone.eval()
    n = min(n_images, len(dataset))
    loader = DataLoader(Subset(dataset, list(range(n))), batch_size=batch_size,
                        shuffle=False, num_workers=4)
    diffs = []
    for images, _ in loader:
        images = images.to(device)
        f_o = backbone(images).mean(dim=(2, 3))     # [B, C] spatial mean post-ReLU
        f_n = backbone(-images).mean(dim=(2, 3))    # contrast-negated
        diffs.append((f_o - f_n).cpu())
    diffs = torch.cat(diffs).numpy()                # [n_img, C]
    PI = diffs.mean(0)                              # [C]

    rng = np.random.default_rng(seed)
    n_img, C = diffs.shape
    null = np.empty((n_null, C))
    for i in range(n_null):
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_img, 1))
        null[i] = np.abs((diffs * signs).mean(0))
    tau = np.percentile(null, pct, axis=0)         # [C]

    on_idx = np.where(PI > tau)[0]
    off_idx = np.where(PI < -tau)[0]
    mix_idx = np.where(np.abs(PI) <= tau)[0]
    return PI, tau, on_idx, off_idx, mix_idx


class KlindtThreeWayReadout(nn.Module):
    """ON/OFF/Mixed factorized readout with channels partitioned by polarity (#2).

    Channels are routed to three groups by their polarity label. Each group has a
    SEPARATE per-neuron non-negative spatial mask. Weights are non-negative for
    ON/OFF (sign carried by channel polarity, as in vanilla Klindt) and SIGNED
    for Mixed (ambiguous-polarity channels can drive OR suppress).
        out = on_contrib + off_contrib + mix_contrib + bias    (linear -> MSE)
    """

    def __init__(self, n_neurons, H, W, on_idx, off_idx, mix_idx,
                 mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4, dropout=0.25):
        super().__init__()
        self.n_neurons = n_neurons
        self.H, self.W = H, W
        self.mask_reg = mask_reg
        self.weights_reg = weights_reg
        self.smooth_reg = smooth_reg
        self.register_buffer('on_idx', torch.as_tensor(on_idx, dtype=torch.long))
        self.register_buffer('off_idx', torch.as_tensor(off_idx, dtype=torch.long))
        self.register_buffer('mix_idx', torch.as_tensor(mix_idx, dtype=torch.long))
        self.n_on, self.n_off, self.n_mix = len(on_idx), len(off_idx), len(mix_idx)
        P = H * W

        if self.n_on > 0:
            self.on_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, P))))
            self.on_w = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, self.n_on))))
        if self.n_off > 0:
            self.off_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, P))))
            self.off_w = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, self.n_off))))
        if self.n_mix > 0:
            self.mix_mask = nn.Parameter(torch.abs(torch.normal(0, 0.01, (n_neurons, P))))
            self.mix_w = nn.Parameter(torch.normal(0, 0.01, (n_neurons, self.n_mix)))  # signed

        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)
        lap = torch.tensor([[0.25, 0.5, 0.25],
                            [0.5, -3.0, 0.5],
                            [0.25, 0.5, 0.25]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('lap', lap)

    def _groups(self):
        g = []
        if self.n_on > 0:  g.append((self.on_idx, self.on_mask, self.on_w))
        if self.n_off > 0: g.append((self.off_idx, self.off_mask, self.off_w))
        if self.n_mix > 0: g.append((self.mix_idx, self.mix_mask, self.mix_w))
        return g

    def _apply_constraints(self):
        with torch.no_grad():
            if self.n_on > 0:  self.on_mask.data.abs_();  self.on_w.data.abs_()
            if self.n_off > 0: self.off_mask.data.abs_(); self.off_w.data.abs_()
            if self.n_mix > 0: self.mix_mask.data.abs_()          # mix_w stays signed

    def forward(self, features):
        # features: [B, C, H, W]
        self._apply_constraints()
        x = self.dropout(features)
        B, C = x.shape[0], x.shape[1]
        x = x.reshape(B, C, self.H * self.W)
        out = torch.zeros(B, self.n_neurons, device=x.device)
        for idx, mask, w in self._groups():
            feat_g = x[:, idx, :]                                  # [B, n_g, P]
            pool_g = torch.einsum('bcp,np->bnc', feat_g, mask)     # [B, N, n_g]
            out = out + (pool_g * w.unsqueeze(0)).sum(-1)
        return out + self.bias

    def _smooth(self, mask):
        m = mask.reshape(self.n_neurons, 1, self.H, self.W)
        lap_m = F.conv2d(F.pad(m, (1, 1, 1, 1)), self.lap)
        return (lap_m.pow(2).sum((1, 2, 3)) / (m.pow(2).sum((1, 2, 3)) + 1e-8)).mean()

    def regularizer(self):
        groups = self._groups()
        reg = sum(self.mask_reg * mask.abs().sum(1).mean() for _, mask, _ in groups)
        reg = reg + sum(self.weights_reg * w.abs().sum(1).mean() for _, _, w in groups)
        if self.smooth_reg > 0:
            reg = reg + sum(self.smooth_reg * self._smooth(mask) for _, mask, _ in groups)
        return reg


class InceptionThreeWayReadoutModel(nn.Module):
    """Frozen Inception (post-ReLU) backbone + ON/OFF/Mixed partitioned readout."""

    def __init__(self, n_neurons, layer_name, on_idx, off_idx, mix_idx,
                 dropout=0.25, mask_reg=1e-4, weights_reg=1e-3, smooth_reg=1e-4):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = InceptionFeatureExtractor(layer_name)
        S = self.backbone.out_spatial
        self.readout = KlindtThreeWayReadout(
            n_neurons, S, S, on_idx, off_idx, mix_idx,
            mask_reg=mask_reg, weights_reg=weights_reg, smooth_reg=smooth_reg, dropout=dropout)

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        return self.readout(features)

    def regularizer(self):
        return self.readout.regularizer()


# ── Cached-feature train / eval (backbone frozen) ──
def train_epoch_cached(model, loader, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for features, responses in loader:
        features, responses = features.to(device), responses.to(device)
        pred = model.readout(features)
        loss = F.mse_loss(pred, responses) + model.regularizer()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total += float(loss.item())
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def eval_epoch_cached(model, loader, device):
    model.eval()
    all_pred, all_target = [], []
    total, n = 0.0, 0
    for features, responses in loader:
        features, responses = features.to(device), responses.to(device)
        pred = model.readout(features)
        total += float(F.mse_loss(pred, responses).item())
        n += 1
        all_pred.append(pred.cpu())
        all_target.append(responses.cpu())
    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)
    corr = correlation_metric(all_pred, all_target)
    return total / max(n, 1), corr.item(), all_pred, all_target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--area', type=str, default='V1', choices=['V1', 'V4', 'IT'])
    parser.add_argument('--n-neurons', type=int, default=50)
    parser.add_argument('--layer', type=str, default=None,
                        help='Inception layer (default: per-area, V1=Conv2d_4a_3x3)')
    parser.add_argument('--monkey', type=str, default='monkeyN',
                        choices=['monkeyN', 'monkeyF'])
    parser.add_argument('--readout', type=str, default='onoff',
                        choices=['single', 'onoff', 'threeway'],
                        help="'single' = one signed mask (baseline); "
                             "'onoff' = two-pathway ON/OFF (pre-ReLU split, criterion #1); "
                             "'threeway' = ON/OFF/Mixed partition by polarity (criterion #2)")
    parser.add_argument('--polarity-images', type=int, default=2000,
                        help='# training images used to estimate channel polarity (threeway)')
    parser.add_argument('--polarity-null', type=int, default=1000,
                        help='# sign-flip permutations for the polarity null (threeway)')
    parser.add_argument('--polarity-pct', type=float, default=97.5,
                        help='percentile of null |PI| used as ON/OFF threshold (threeway)')
    parser.add_argument('--polarity-npz', type=str, default=None,
                        help='Load ON/OFF/Mixed channel idx (keys on_idx/off_idx/mix_idx) from this '
                             'npz instead of computing criterion #2 (e.g. criterion #3 spot labels).')
    parser.add_argument('--run-suffix', type=str, default='',
                        help='Extra suffix appended to the output dir name (e.g. _crit3).')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dropout', type=float, default=0.25)
    parser.add_argument('--mask-reg', type=float, default=1e-4)
    parser.add_argument('--weights-reg', type=float, default=1e-3)
    parser.add_argument('--smooth-reg', type=float, default=1e-4)
    args = parser.parse_args()

    layer_name = args.layer or DEFAULT_LAYERS[args.area]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Area: {args.area} | Layer: {layer_name} | Monkey: {args.monkey}")

    monkey_suffix = f"_{args.monkey}" if args.monkey != "monkeyN" else ""
    tag = {'single': 'klindtreadout', 'onoff': 'klindtreadout_onoff',
           'threeway': 'klindtreadout_threeway'}[args.readout]
    out_dir = os.path.join(
        OUTPUT_DIR,
        f"{args.area}_top{args.n_neurons}_{layer_name}_{tag}{args.run_suffix}_seed{args.seed}{monkey_suffix}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}  (readout={args.readout})")

    # ── Data (identical to baseline) ──
    print("Loading TVSD data...")
    data = load_tvsd_data(args.area, args.n_neurons, monkey=args.monkey)

    transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    train_dataset = TVSDDataset(THINGS_DIR, data['train_responses'],
                                data['train_paths'], transform, input_channels=3)
    test_dataset = TVSDDataset(THINGS_DIR, data['test_responses'],
                               data['test_paths'], transform, input_channels=3)

    n_train = int(0.9 * len(train_dataset))
    n_val = len(train_dataset) - n_train

    # ── Model ──
    extra_cfg = {}
    if args.readout == 'threeway':
        if args.polarity_npz:
            print(f"Loading ON/OFF/Mixed partition from {args.polarity_npz}")
            _d = np.load(args.polarity_npz)
            on_idx, off_idx, mix_idx = _d['on_idx'], _d['off_idx'], _d['mix_idx']
            pol_source = os.path.basename(args.polarity_npz)
        else:
            print("Estimating ON/OFF/Mixed polarity partition (criterion #2, contrast-negation)...")
            pol_bb = InceptionFeatureExtractor(layer_name).to(device)
            PI, tau, on_idx, off_idx, mix_idx = compute_polarity_groups(
                pol_bb, train_dataset, device,
                n_images=args.polarity_images, n_null=args.polarity_null, pct=args.polarity_pct)
            del pol_bb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            np.savez(os.path.join(out_dir, 'polarity.npz'),
                     PI=PI, tau=tau, on_idx=on_idx, off_idx=off_idx, mix_idx=mix_idx)
            pol_source = 'criterion2_negation'
        print(f"  channels: ON={len(on_idx)}, OFF={len(off_idx)}, MIXED={len(mix_idx)} "
              f"(source={pol_source})")
        model = InceptionThreeWayReadoutModel(
            n_neurons=args.n_neurons, layer_name=layer_name,
            on_idx=on_idx, off_idx=off_idx, mix_idx=mix_idx,
            dropout=args.dropout, mask_reg=args.mask_reg,
            weights_reg=args.weights_reg, smooth_reg=args.smooth_reg).to(device)
        extra_cfg = {'on_idx': np.asarray(on_idx).tolist(), 'off_idx': np.asarray(off_idx).tolist(),
                     'mix_idx': np.asarray(mix_idx).tolist(), 'polarity_pct': args.polarity_pct,
                     'polarity_source': pol_source}
    else:
        ModelCls = InceptionOnOffReadoutModel if args.readout == 'onoff' else InceptionKlindtReadoutModel
        model = ModelCls(
            n_neurons=args.n_neurons, layer_name=layer_name, dropout=args.dropout,
            mask_reg=args.mask_reg, weights_reg=args.weights_reg, smooth_reg=args.smooth_reg,
        ).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total")

    # ── Pre-extract frozen features once (same split logic as baseline) ──
    print("Pre-extracting Inception features (one-time)...")
    full_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)
    all_features, all_responses = preextract_features(model, full_loader, device)
    print(f"  Features shape: {tuple(all_features.shape)}")
    test_full_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                  num_workers=4, pin_memory=True)
    test_features, test_responses = preextract_features(model, test_full_loader, device)

    gen = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(all_features), generator=gen).tolist()
    train_indices, val_indices = indices[:n_train], indices[n_train:]

    train_cached = CachedFeatureDataset(all_features[train_indices], all_responses[train_indices])
    val_cached = CachedFeatureDataset(all_features[val_indices], all_responses[val_indices])
    test_cached = CachedFeatureDataset(test_features, test_responses)

    train_loader = DataLoader(train_cached, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_cached, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_cached, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Train: {len(train_cached)}, Val: {len(val_cached)}, Test: {len(test_cached)}")

    # ── Train readout ──
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_corr = -1.0
    epochs_without_improvement = 0
    train_losses, val_losses, val_corrs = [], [], []

    for epoch in range(args.epochs):
        train_loss = train_epoch_cached(model, train_loader, optimizer, device)
        val_loss, val_corr, _, _ = eval_epoch_cached(model, val_loader, device)
        scheduler.step()

        train_losses.append(train_loss); val_losses.append(val_loss); val_corrs.append(val_corr)

        if val_corr > best_val_corr:
            best_val_corr = val_corr
            epochs_without_improvement = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'area': args.area,
                    'n_neurons': args.n_neurons,
                    'layer_name': layer_name,
                    'backbone': 'inception',
                    'readout': {'single': 'klindt_factorized_single', 'onoff': 'klindt_onoff',
                                'threeway': 'klindt_threeway'}[args.readout],
                    'readout_kind': args.readout,
                    'monkey': args.monkey,
                    'neuron_indices': data['neuron_indices'],
                    'oracle': data['oracle'],
                    'seed': args.seed,
                    'mask_reg': args.mask_reg,
                    'weights_reg': args.weights_reg,
                    'smooth_reg': args.smooth_reg,
                    'dropout': args.dropout,
                    **extra_cfg,
                },
                'epoch': epoch,
                'val_corr': val_corr,
            }, os.path.join(out_dir, 'best_model.pt'))
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}: train={train_loss:.4f}, "
                  f"val={val_loss:.4f}, corr={val_corr:.3f} (best={best_val_corr:.3f})")

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # ── Final test on best checkpoint ──
    ckpt = torch.load(os.path.join(out_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    test_loss, test_corr, test_pred, test_tgt = eval_epoch_cached(model, test_loader, device)
    print(f"\nTest: loss={test_loss:.4f}, mean corr={test_corr:.3f} "
          f"(best val corr={best_val_corr:.3f} @ epoch {ckpt['epoch']+1})")

    per_neuron = np.array([
        torch.corrcoef(torch.stack([test_pred[:, n], test_tgt[:, n]]))[0, 1].item()
        for n in range(args.n_neurons)
    ])
    print(f"Per-neuron test corr: mean={per_neuron.mean():.3f}, "
          f"median={np.median(per_neuron):.3f}, "
          f"range=[{per_neuron.min():.3f}, {per_neuron.max():.3f}]")

    np.save(os.path.join(out_dir, 'per_neuron_test_corr.npy'), per_neuron)

    # ── Plots (mirror baseline dir layout) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label='train'); ax1.plot(val_losses, label='val')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE + reg'); ax1.legend()
    ax1.set_title(f'{args.area} ({layer_name}) Klindt readout — Loss')
    ax2.plot(val_corrs, label='val corr')
    ax2.axhline(y=best_val_corr, color='r', ls='--', alpha=0.5, label=f'best={best_val_corr:.3f}')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Pearson r'); ax2.legend()
    ax2.set_title(f'{args.area} — Correlation')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_curves.pdf'), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(args.n_neurons), per_neuron, alpha=0.7)
    ax.axhline(y=per_neuron.mean(), color='r', ls='--', label=f'mean={per_neuron.mean():.3f}')
    ax.set_xlabel('Neuron (sorted by oracle)'); ax.set_ylabel('Test Pearson r')
    ax.set_title(f'{args.area} ({layer_name}) Klindt readout — Per-neuron')
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'per_neuron_correlation.pdf'), dpi=150)
    plt.close()

    print(f"\nSaved to: {out_dir}")


if __name__ == '__main__':
    main()
