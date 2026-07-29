"""
Train CNN encoding models that predict macaque V1/V4/IT neural responses from images.
Uses TVSD (THINGS Ventral-stream Spiking Dataset) data.

Architecture: Pretrained InceptionV3 backbone (following Papale et al. 2025) with
per-layer linear readout. For each area, we select the best Inception layer.

Usage:
    python train_encoding_cnn.py --area V1 --gpu 0 --n-neurons 50
    python train_encoding_cnn.py --area V4 --gpu 0 --n-neurons 50 --layer Mixed_5d
    python train_encoding_cnn.py --area IT --gpu 0 --n-neurons 50 --layer Mixed_7c

The model takes 64x64 grayscale images (replicated to 3ch for Inception) and predicts
firing rates for the top-N neurons (selected by oracle correlation) in the specified area.
"""
import os
import argparse
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms, models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Paths ──
# All paths are centralised in paths.py and overridable via environment
# variables (TVSD_DIR / THINGS_DIR / ENCODING_OUTPUT_DIR).
from paths import DATA_DIR, TVSD_DIR, THINGS_DIR, OUTPUT_DIR, require

TARGET_SIZE = 64

# Electrode-to-area mapping (normalized MUA, already remapped)
AREA_MAP_MONKEY_N = {
    "V1": (0, 512),
    "V4": (512, 768),
    "IT": (768, 1024),
}

AREA_MAP_MONKEY_F = {
    "V1": (0, 512),
    "IT": (513, 832),
    "V4": (833, 1024),
}

# Default best Inception layers per area (from Papale et al. 2025 —
# early layers for V1, mid for V4, deep for IT)
DEFAULT_LAYERS = {
    "V1": "Conv2d_4a_3x3",   # early: oriented edges
    "V4": "Mixed_5d",         # mid: textures, curvature
    "IT": "Mixed_7c",         # deep: object-level
}

# ── Feature extractor ──
class InceptionFeatureExtractor(nn.Module):
    """Extract features from a specific layer of pretrained InceptionV3."""

    def __init__(self, layer_name="Mixed_5d"):
        super().__init__()
        self.layer_name = layer_name

        # Load pretrained Inception
        inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        inception.eval()

        # Build a sequential of layers up to the target
        self.features = nn.Sequential()
        self._build_features(inception, layer_name)

        # Freeze backbone
        for param in self.features.parameters():
            param.requires_grad = False

        # Determine output channels by running a dummy input
        with torch.no_grad():
            dummy = torch.randn(1, 3, TARGET_SIZE, TARGET_SIZE)
            out = self.features(dummy)
            self.out_channels = out.shape[1]
            self.out_spatial = out.shape[2]
            print(f"InceptionV3 layer '{layer_name}': "
                  f"output shape = {out.shape[1]}x{out.shape[2]}x{out.shape[3]}")

    def _build_features(self, inception, target_layer):
        """Build sequential up to target layer, following InceptionV3 structure."""
        # InceptionV3 forward order (from torchvision source):
        layer_order = [
            ('Conv2d_1a_3x3', inception.Conv2d_1a_3x3),
            ('Conv2d_2a_3x3', inception.Conv2d_2a_3x3),
            ('Conv2d_2b_3x3', inception.Conv2d_2b_3x3),
            ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),
            ('Conv2d_3b_1x1', inception.Conv2d_3b_1x1),
            ('Conv2d_4a_3x3', inception.Conv2d_4a_3x3),
            ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),
            ('Mixed_5b', inception.Mixed_5b),
            ('Mixed_5c', inception.Mixed_5c),
            ('Mixed_5d', inception.Mixed_5d),
            ('Mixed_6a', inception.Mixed_6a),
            ('Mixed_6b', inception.Mixed_6b),
            ('Mixed_6c', inception.Mixed_6c),
            ('Mixed_6d', inception.Mixed_6d),
            ('Mixed_6e', inception.Mixed_6e),
            ('Mixed_7a', inception.Mixed_7a),
            ('Mixed_7b', inception.Mixed_7b),
            ('Mixed_7c', inception.Mixed_7c),
        ]

        for name, module in layer_order:
            self.features.add_module(name, module)
            if name == target_layer:
                break

    def forward(self, x):
        return self.features(x)


class InceptionEncodingModel(nn.Module):
    """
    Inception backbone + per-neuron spatial readout.
    Each neuron has a learned spatial attention mask + feature weight vector.
    """

    def __init__(self, n_neurons, layer_name="Mixed_5d", dropout=0.25):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = InceptionFeatureExtractor(layer_name)

        C = self.backbone.out_channels
        S = self.backbone.out_spatial

        # Per-neuron Gaussian-like spatial readout
        # Learnable parameters: position (mu_x, mu_y), width (sigma), feature weights
        self.mu = nn.Parameter(torch.randn(n_neurons, 2) * 0.3)  # spatial position
        self.sigma = nn.Parameter(torch.ones(n_neurons) * 0.5)   # spatial width
        self.feature_weights = nn.Parameter(torch.randn(n_neurons, C) * 0.01)
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)

        # Create spatial grid
        grid_x = torch.linspace(-1, 1, S)
        grid_y = torch.linspace(-1, 1, S)
        self.register_buffer('grid_x', grid_x)
        self.register_buffer('grid_y', grid_y)

    def _spatial_attention(self):
        """Compute Gaussian spatial attention masks for all neurons. [N, H, W]"""
        # mu: [N, 2], sigma: [N]
        gx = self.grid_x.unsqueeze(0)  # [1, W]
        gy = self.grid_y.unsqueeze(0)  # [1, H]
        mu_x = self.mu[:, 0:1]  # [N, 1]
        mu_y = self.mu[:, 1:2]  # [N, 1]
        sigma = self.sigma.unsqueeze(1).clamp(min=0.05)  # [N, 1]

        # 2D Gaussian: exp(-((x-mu_x)^2 + (y-mu_y)^2) / (2*sigma^2))
        dist_x = ((gx - mu_x) ** 2)  # [N, W]
        dist_y = ((gy - mu_y) ** 2)  # [N, H]
        # Outer product for 2D
        attn = torch.exp(-(dist_y.unsqueeze(2) + dist_x.unsqueeze(1)) / (2 * sigma.unsqueeze(1) ** 2))
        # Normalize
        attn = attn / (attn.sum(dim=(1, 2), keepdim=True) + 1e-8)
        return attn  # [N, H, W]

    def forward(self, x):
        # x: [B, 3, 64, 64] (grayscale replicated to 3 channels)
        with torch.no_grad():
            features = self.backbone(x)  # [B, C, H, W]

        features = self.dropout(features)

        # Spatial attention
        attn = self._spatial_attention()  # [N, H, W]

        # Weighted spatial average: [B, C, H, W] * [N, H, W] -> [B, N, C]
        # features: [B, C, H, W] -> [B, 1, C, H, W]
        # attn: [N, H, W] -> [1, N, 1, H, W]
        feat_exp = features.unsqueeze(1)     # [B, 1, C, H, W]
        attn_exp = attn.unsqueeze(0).unsqueeze(2)  # [1, N, 1, H, W]
        pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))  # [B, N, C]

        # Feature readout: [B, N, C] * [N, C] -> [B, N]
        w = self.feature_weights.unsqueeze(0)  # [1, N, C]
        output = (pooled * w).sum(dim=-1) + self.bias  # [B, N]

        return output


# ── ResNet-50 Feature Extractor ──

RESNET_DEFAULT_LAYERS = {
    "V1": "layer1",
    "V4": "layer2",
    "IT": "layer3",
}


class ResNetFeatureExtractor(nn.Module):
    """Extract features from a specific layer of pretrained ResNet-50."""

    # ImageNet normalization (applied inside forward)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    def __init__(self, layer_name="layer1"):
        super().__init__()
        self.layer_name = layer_name

        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        resnet.eval()

        # Build flat list of (name, module) following forward order
        self.features = nn.Sequential()
        self._build_features(resnet, layer_name)

        for param in self.features.parameters():
            param.requires_grad = False

        # Register normalization buffers
        self.register_buffer('norm_mean',
                             torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('norm_std',
                             torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1))

        with torch.no_grad():
            dummy = torch.randn(1, 3, TARGET_SIZE, TARGET_SIZE)
            out = self.forward(dummy)
            self.out_channels = out.shape[1]
            self.out_spatial = out.shape[2]
            print(f"ResNet50 layer '{layer_name}': "
                  f"output shape = {out.shape[1]}x{out.shape[2]}x{out.shape[3]}")

    def _build_features(self, resnet, target_layer):
        layer_order = [
            ('conv1', nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)),
            ('maxpool', resnet.maxpool),
        ]
        for group_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            group = getattr(resnet, group_name)
            for i, block in enumerate(group):
                layer_order.append((f'{group_name}.{i}', block))
            # Aggregate name = after last sub-block
            layer_order.append((group_name, nn.Identity()))

        for name, module in layer_order:
            if not isinstance(module, nn.Identity):
                self.features.add_module(name.replace('.', '_'), module)
            if name == target_layer:
                break

    def forward(self, x):
        # Apply ImageNet normalization (input is [0,1] range)
        x = (x - self.norm_mean.to(x.device)) / self.norm_std.to(x.device)
        return self.features(x)


class ResNetEncodingModel(nn.Module):
    """
    ResNet-50 backbone + per-neuron spatial readout.
    Identical readout structure as InceptionEncodingModel.
    """

    def __init__(self, n_neurons, layer_name="layer1", dropout=0.25):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = ResNetFeatureExtractor(layer_name)

        C = self.backbone.out_channels
        S = self.backbone.out_spatial

        self.mu = nn.Parameter(torch.randn(n_neurons, 2) * 0.3)
        self.sigma = nn.Parameter(torch.ones(n_neurons) * 0.5)
        self.feature_weights = nn.Parameter(torch.randn(n_neurons, C) * 0.01)
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)

        grid_x = torch.linspace(-1, 1, S)
        grid_y = torch.linspace(-1, 1, S)
        self.register_buffer('grid_x', grid_x)
        self.register_buffer('grid_y', grid_y)

    def _spatial_attention(self):
        gx = self.grid_x.unsqueeze(0)
        gy = self.grid_y.unsqueeze(0)
        mu_x = self.mu[:, 0:1]
        mu_y = self.mu[:, 1:2]
        sigma = self.sigma.unsqueeze(1).clamp(min=0.05)
        dist_x = ((gx - mu_x) ** 2)
        dist_y = ((gy - mu_y) ** 2)
        attn = torch.exp(-(dist_y.unsqueeze(2) + dist_x.unsqueeze(1))
                         / (2 * sigma.unsqueeze(1) ** 2))
        attn = attn / (attn.sum(dim=(1, 2), keepdim=True) + 1e-8)
        return attn

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
        features = self.dropout(features)
        attn = self._spatial_attention()
        feat_exp = features.unsqueeze(1)
        attn_exp = attn.unsqueeze(0).unsqueeze(2)
        pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))
        w = self.feature_weights.unsqueeze(0)
        output = (pooled * w).sum(dim=-1) + self.bias
        return output


# ── Klindt 2017 NeurIPS backbone (trained from scratch, NOT frozen) ──
class KlindtFeatureExtractor(nn.Module):
    """Klindt 2017 (NeurIPS) CNN backbone — matches the paper's spec.

    Three conv layers with VALID padding, BatchNorm + ELU between each:
        Conv1: in_ch -> 3,  k=5   (64x64 -> 60x60)    [color-opponent-like bottleneck]
        Conv2:    3 -> 32, k=5    (60x60 -> 56x56)
        Conv3:   32 -> 64, k=5    (56x56 -> 52x52)

    Trained end-to-end (unlike Inception/ResNet which are frozen).
    """

    def __init__(self, in_channels=1, channels=(3, 16, 32), kernels=(5, 5, 5)):
        super().__init__()
        c0, c1, c2 = channels
        k0, k1, k2 = kernels
        self.conv1 = nn.Conv2d(in_channels, c0, kernel_size=k0)
        self.bn1   = nn.BatchNorm2d(c0)
        self.conv2 = nn.Conv2d(c0, c1, kernel_size=k1)
        self.bn2   = nn.BatchNorm2d(c1)
        self.conv3 = nn.Conv2d(c1, c2, kernel_size=k2)
        self.bn3   = nn.BatchNorm2d(c2)
        self.out_channels = c2
        # Output spatial size for 64x64 input under VALID padding
        self.out_spatial = TARGET_SIZE - (k0 - 1) - (k1 - 1) - (k2 - 1)

    def forward(self, x):
        x = F.elu(self.bn1(self.conv1(x)))
        x = F.elu(self.bn2(self.conv2(x)))
        x = F.elu(self.bn3(self.conv3(x)))
        return x  # [B, c2, 52, 52]


class KlindtEncodingModel(nn.Module):
    """Klindt CNN + Gaussian-mask per-neuron readout (same readout API
    as Inception/ResNet encoders, so downstream analysis is identical).

    NOTE: backbone is TRAINABLE — features cannot be pre-extracted.
    """

    def __init__(self, n_neurons, in_channels=1, dropout=0.10):
        super().__init__()
        self.n_neurons = n_neurons
        self.backbone = KlindtFeatureExtractor(in_channels=in_channels)
        C = self.backbone.out_channels
        S = self.backbone.out_spatial

        self.mu = nn.Parameter(torch.randn(n_neurons, 2) * 0.3)
        self.sigma = nn.Parameter(torch.ones(n_neurons) * 0.5)
        self.feature_weights = nn.Parameter(torch.randn(n_neurons, C) * 0.01)
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.dropout = nn.Dropout(p=dropout)

        grid_x = torch.linspace(-1, 1, S)
        grid_y = torch.linspace(-1, 1, S)
        self.register_buffer('grid_x', grid_x)
        self.register_buffer('grid_y', grid_y)

    def _spatial_attention(self):
        gx = self.grid_x.unsqueeze(0)
        gy = self.grid_y.unsqueeze(0)
        mu_x = self.mu[:, 0:1]
        mu_y = self.mu[:, 1:2]
        sigma = self.sigma.unsqueeze(1).clamp(min=0.05)
        dist_x = ((gx - mu_x) ** 2)
        dist_y = ((gy - mu_y) ** 2)
        attn = torch.exp(-(dist_y.unsqueeze(2) + dist_x.unsqueeze(1)) / (2 * sigma.unsqueeze(1) ** 2))
        attn = attn / (attn.sum(dim=(1, 2), keepdim=True) + 1e-8)
        return attn

    def forward(self, x):
        # x: [B, in_channels, 64, 64] — single-channel input
        features = self.backbone(x)             # [B, C, H, W]
        features = self.dropout(features)
        attn = self._spatial_attention()        # [N, H, W]
        feat_exp = features.unsqueeze(1)        # [B, 1, C, H, W]
        attn_exp = attn.unsqueeze(0).unsqueeze(2)  # [1, N, 1, H, W]
        pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))  # [B, N, C]
        w = self.feature_weights.unsqueeze(0)
        return (pooled * w).sum(dim=-1) + self.bias  # [B, N]


# ── Dataset ──
class TVSDDataset(Dataset):
    """TVSD dataset: pairs THINGS images with macaque neural responses."""

    def __init__(self, images_dir, neural_responses, image_paths, transform=None,
                 input_channels=3):
        self.images_dir = images_dir
        self.neural_responses = neural_responses  # [n_neurons, n_images]
        self.image_paths = image_paths
        self.transform = transform
        self.input_channels = input_channels  # 3 for Inception/ResNet, 1 for Klindt

        # Validate images exist
        self.valid_indices = []
        for i, path in enumerate(image_paths):
            path_fixed = path.replace('\\', '/')
            full_path = os.path.join(images_dir, path_fixed)
            if os.path.exists(full_path):
                self.valid_indices.append(i)

        print(f"Found {len(self.valid_indices)}/{len(image_paths)} valid images")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        path = self.image_paths[real_idx].replace('\\', '/')
        full_path = os.path.join(self.images_dir, path)

        img = Image.open(full_path).convert('L')  # grayscale
        if self.transform:
            img = self.transform(img)

        # Optionally replicate grayscale to 3 channels (for Inception/ResNet)
        if img.shape[0] == 1 and self.input_channels == 3:
            img = img.repeat(3, 1, 1)

        response = torch.tensor(
            self.neural_responses[:, real_idx], dtype=torch.float32
        )
        return img, response


# ── Training ──
def correlation_metric(pred, target):
    """Per-neuron Pearson correlation, averaged across neurons."""
    pred_c = pred - pred.mean(dim=0, keepdim=True)
    target_c = target - target.mean(dim=0, keepdim=True)
    num = (pred_c * target_c).sum(dim=0)
    den = (pred_c.norm(dim=0) * target_c.norm(dim=0)).clamp(min=1e-8)
    return (num / den).mean()


@torch.no_grad()
def preextract_features(model, loader, device):
    """Extract Inception backbone features once for all images.
    Returns features [N, C, H, W] and responses [N, n_neurons]."""
    model.eval()
    all_features = []
    all_responses = []
    for images, responses in loader:
        images = images.to(device)
        features = model.backbone(images)  # [B, C, H, W]
        all_features.append(features.cpu())
        all_responses.append(responses)
    return torch.cat(all_features, dim=0), torch.cat(all_responses, dim=0)


class CachedFeatureDataset(torch.utils.data.Dataset):
    """Dataset of pre-extracted features + responses for fast readout training."""
    def __init__(self, features, responses):
        self.features = features
        self.responses = responses
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        return self.features[idx], self.responses[idx]


def train_epoch_cached(model, loader, optimizer, device):
    """Train readout on pre-extracted features (backbone skipped)."""
    model.train()
    total_loss = 0
    n = 0
    for features, responses in loader:
        features, responses = features.to(device), responses.to(device)
        # Apply dropout + spatial readout directly on cached features
        features_drop = model.dropout(features)
        attn = model._spatial_attention()
        feat_exp = features_drop.unsqueeze(1)
        attn_exp = attn.unsqueeze(0).unsqueeze(2)
        pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))
        w = model.feature_weights.unsqueeze(0)
        pred = (pooled * w).sum(dim=-1) + model.bias
        loss = F.mse_loss(pred, responses)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / n


@torch.no_grad()
def eval_epoch_cached(model, loader, device):
    """Evaluate readout on pre-extracted features."""
    model.eval()
    all_pred, all_target = [], []
    total_loss = 0
    n = 0
    for features, responses in loader:
        features, responses = features.to(device), responses.to(device)
        attn = model._spatial_attention()
        feat_exp = features.unsqueeze(1)
        attn_exp = attn.unsqueeze(0).unsqueeze(2)
        pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))
        w = model.feature_weights.unsqueeze(0)
        pred = (pooled * w).sum(dim=-1) + model.bias
        loss = F.mse_loss(pred, responses)
        total_loss += loss.item()
        n += 1
        all_pred.append(pred.cpu())
        all_target.append(responses.cpu())
    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)
    corr = correlation_metric(all_pred, all_target)
    return total_loss / n, corr.item()


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    n = 0
    for images, responses in loader:
        images, responses = images.to(device), responses.to(device)
        pred = model(images)
        loss = F.mse_loss(pred, responses)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / n


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    all_pred, all_target = [], []
    total_loss = 0
    n = 0
    for images, responses in loader:
        images, responses = images.to(device), responses.to(device)
        pred = model(images)
        loss = F.mse_loss(pred, responses)
        total_loss += loss.item()
        n += 1
        all_pred.append(pred.cpu())
        all_target.append(responses.cpu())
    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)
    corr = correlation_metric(all_pred, all_target)
    return total_loss / n, corr.item()


def load_tvsd_data(area, n_neurons, monkey="monkeyN"):
    """Load TVSD neural responses and select top neurons by oracle correlation."""
    mat_path = os.path.join(TVSD_DIR, f"{monkey}_THINGS_normMUA.mat")
    require(mat_path, f"TVSD responses for {monkey}")
    require(THINGS_DIR, "THINGS stimulus images")
    f = h5py.File(mat_path, 'r')

    train_mua = f['train_MUA'][:].T  # -> [electrodes, images]
    test_mua = f['test_MUA'][:].T
    oracle = f['oracle'][:].flatten()

    area_map = AREA_MAP_MONKEY_F if monkey == "monkeyF" else AREA_MAP_MONKEY_N
    start, end = area_map[area]
    area_train = train_mua[start:end]
    area_test = test_mua[start:end]
    area_oracle = oracle[start:end]

    top_indices = np.argsort(area_oracle)[::-1][:n_neurons]
    selected_train = area_train[top_indices]
    selected_test = area_test[top_indices]
    selected_oracle = area_oracle[top_indices]

    print(f"\n{area}: selected top-{n_neurons} neurons (oracle range: "
          f"[{selected_oracle.min():.3f}, {selected_oracle.max():.3f}], "
          f"median: {np.median(selected_oracle):.3f})")

    # Load image paths
    imgs_f = h5py.File(require(os.path.join(TVSD_DIR, "things_imgs.mat"),
                               "TVSD image-path index (things_imgs.mat)"), 'r')

    def decode_paths(ds):
        paths = []
        for i in range(ds.shape[0]):
            ref = ds[i, 0]
            obj = imgs_f[ref]
            chars = obj[:]
            s = ''.join(chr(c) for c in chars.flatten())
            paths.append(s)
        return paths

    train_paths = decode_paths(imgs_f['train_imgs']['things_path'])
    test_paths = decode_paths(imgs_f['test_imgs']['things_path'])
    imgs_f.close()
    f.close()

    return {
        'train_responses': selected_train,
        'test_responses': selected_test,
        'train_paths': train_paths,
        'test_paths': test_paths,
        'neuron_indices': top_indices,
        'oracle': selected_oracle,
    }


def _train_klindt(model, train_loader, val_loader, test_loader,
                  args, out_dir, layer_name, data, device):
    """End-to-end training loop for the Klindt backbone.

    Mirrors the cached-feature loop used by Inception/ResNet (same optimizer,
    scheduler, save format, plots, per-neuron correlation) but runs the full
    model on raw images each step since the backbone is trainable.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_corr = -1
    epochs_without_improvement = 0
    train_losses, val_losses, val_corrs = [], [], []

    l1_lambda = float(getattr(args, "klindt_l1", 0.0) or 0.0)
    if l1_lambda > 0:
        print(f"  L1 reg on feature_weights: lambda = {l1_lambda}")

    def _train_one_epoch():
        model.train()
        total = 0.0; n = 0
        for images, responses in train_loader:
            images, responses = images.to(device), responses.to(device)
            pred = model(images)
            loss = F.mse_loss(pred, responses)
            if l1_lambda > 0 and hasattr(model, "feature_weights"):
                loss = loss + l1_lambda * model.feature_weights.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.item()); n += 1
        return total / max(n, 1)

    for epoch in range(args.epochs):
        train_loss = _train_one_epoch()
        val_loss, val_corr = eval_epoch(model, val_loader, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_corrs.append(val_corr)

        if val_corr > best_val_corr:
            best_val_corr = val_corr
            epochs_without_improvement = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'area': args.area,
                    'n_neurons': args.n_neurons,
                    'layer_name': layer_name,
                    'backbone': args.backbone,
                    'monkey': args.monkey,
                    'neuron_indices': data['neuron_indices'],
                    'oracle': data['oracle'],
                    'seed': args.seed,
                },
                'epoch': epoch,
                'val_corr': val_corr,
            }, os.path.join(out_dir, 'best_model.pt'))
        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}: "
                  f"train={train_loss:.4f}, val={val_loss:.4f}, "
                  f"corr={val_corr:.3f} (best={best_val_corr:.3f})")

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch+1} "
                  f"(no improvement for {args.patience} epochs)")
            break

    # Final test
    test_loss, test_corr = eval_epoch(model, test_loader, device)
    print(f"\nTest: loss={test_loss:.4f}, corr={test_corr:.3f}")

    # Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label='train')
    ax1.plot(val_losses, label='val')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss')
    ax1.legend(); ax1.set_title(f'{args.area} (klindt) — Loss')
    ax2.plot(val_corrs, label='val corr')
    ax2.axhline(y=best_val_corr, color='r', ls='--', alpha=0.5,
                label=f'best={best_val_corr:.3f}')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Pearson r')
    ax2.legend(); ax2.set_title(f'{args.area} — Correlation')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_curves.pdf'), dpi=150)
    plt.close()

    # Per-neuron test correlation on the best checkpoint
    ckpt = torch.load(os.path.join(out_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    all_pred, all_target = [], []
    with torch.no_grad():
        for images, responses in test_loader:
            images = images.to(device)
            pred = model(images)
            all_pred.append(pred.cpu())
            all_target.append(responses)
    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)

    per_neuron = []
    for n in range(args.n_neurons):
        c = torch.corrcoef(torch.stack([all_pred[:, n], all_target[:, n]]))[0, 1].item()
        per_neuron.append(c)
    per_neuron = np.array(per_neuron)

    print(f"Per-neuron test corr: mean={per_neuron.mean():.3f}, "
          f"median={np.median(per_neuron):.3f}, "
          f"range=[{per_neuron.min():.3f}, {per_neuron.max():.3f}]")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(args.n_neurons), per_neuron, alpha=0.7)
    ax.axhline(y=per_neuron.mean(), color='r', ls='--',
               label=f'mean={per_neuron.mean():.3f}')
    ax.set_xlabel('Neuron (sorted by oracle)')
    ax.set_ylabel('Test Pearson r')
    ax.set_title(f'{args.area} (klindt) — Per-neuron prediction')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'per_neuron_correlation.pdf'), dpi=150)
    plt.close()

    print(f"\nSaved to: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--area', type=str, required=True, choices=['V1', 'V4', 'IT'])
    parser.add_argument('--n-neurons', type=int, default=50)
    parser.add_argument('--layer', type=str, default=None,
                        help='Layer name (default: auto per area)')
    parser.add_argument('--backbone', type=str, default='inception',
                        choices=['inception', 'resnet50', 'klindt'])
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--patience', type=int, default=0,
                        help='Early stopping patience (0 = disabled)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--monkey', type=str, default='monkeyN',
                        choices=['monkeyN', 'monkeyF'])
    parser.add_argument('--klindt-l1', type=float, default=0.0,
                        help='L1 penalty on Klindt feature_weights (sparsity).')
    args = parser.parse_args()

    if args.backbone == 'resnet50':
        layer_name = args.layer or RESNET_DEFAULT_LAYERS[args.area]
    elif args.backbone == 'klindt':
        layer_name = 'klindt'  # whole network, no layer choice
    else:
        layer_name = args.layer or DEFAULT_LAYERS[args.area]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}, Area: {args.area}, Layer: {layer_name}")

    monkey_suffix = f"_{args.monkey}" if args.monkey != "monkeyN" else ""
    if args.backbone == 'resnet50':
        out_dir = os.path.join(OUTPUT_DIR, f"{args.area}_top{args.n_neurons}_resnet50_{layer_name}_seed{args.seed}{monkey_suffix}")
    elif args.backbone == 'klindt':
        out_dir = os.path.join(OUTPUT_DIR, f"{args.area}_top{args.n_neurons}_klindt_seed{args.seed}{monkey_suffix}")
    else:
        out_dir = os.path.join(OUTPUT_DIR, f"{args.area}_top{args.n_neurons}_{layer_name}_seed{args.seed}{monkey_suffix}")
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    print("Loading TVSD data...")
    data = load_tvsd_data(args.area, args.n_neurons, monkey=args.monkey)

    # Transforms — Inception expects ~299x299 but we use 64x64 (works fine, just lower res)
    transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # Datasets — Klindt uses 1-channel grayscale; Inception/ResNet need 3-ch
    in_ch = 1 if args.backbone == 'klindt' else 3
    print("Creating datasets...")
    train_dataset = TVSDDataset(THINGS_DIR, data['train_responses'],
                                data['train_paths'], transform,
                                input_channels=in_ch)
    test_dataset = TVSDDataset(THINGS_DIR, data['test_responses'],
                               data['test_paths'], transform,
                               input_channels=in_ch)

    n_train = int(0.9 * len(train_dataset))
    n_val = len(train_dataset) - n_train
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    print(f"Train: {n_train}, Val: {n_val}, Test: {len(test_dataset)}")

    # Model — Inception/ResNet have frozen backbones (readout only trainable);
    # Klindt is trained end-to-end from scratch.
    if args.backbone == 'resnet50':
        model = ResNetEncodingModel(
            n_neurons=args.n_neurons,
            layer_name=layer_name,
            dropout=0.25,
        ).to(device)
    elif args.backbone == 'klindt':
        model = KlindtEncodingModel(
            n_neurons=args.n_neurons,
            in_channels=1,
            dropout=0.10,
        ).to(device)
    else:
        model = InceptionEncodingModel(
            n_neurons=args.n_neurons,
            layer_name=layer_name,
            dropout=0.25,
        ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total")

    # Branch A (klindt): backbone is trainable → train end-to-end on images.
    # Branch B (inception/resnet): backbone frozen → cache features and only
    # train the readout.
    if args.backbone == 'klindt':
        _train_klindt(model, train_loader, val_loader, test_loader,
                      args, out_dir, layer_name, data, device)
        return

    # Pre-extract backbone features once (backbone is frozen, no need to re-run)
    print(f"Pre-extracting {args.backbone} features (one-time)...")
    # Use full train_dataset for extraction, then split
    full_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)
    all_features, all_responses = preextract_features(model, full_loader, device)
    print(f"  Features shape: {all_features.shape}")

    test_full_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                   num_workers=4, pin_memory=True)
    test_features, test_responses = preextract_features(model, test_full_loader, device)

    # Split into train/val using same indices as random_split
    gen = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(all_features), generator=gen).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_cached = CachedFeatureDataset(all_features[train_indices], all_responses[train_indices])
    val_cached = CachedFeatureDataset(all_features[val_indices], all_responses[val_indices])
    test_cached = CachedFeatureDataset(test_features, test_responses)

    train_loader = DataLoader(train_cached, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_cached, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader_cached = DataLoader(test_cached, batch_size=args.batch_size, shuffle=False,
                                     num_workers=0, pin_memory=True)

    print("Feature extraction done. Training readout only...")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_corr = -1
    epochs_without_improvement = 0
    train_losses, val_losses, val_corrs = [], [], []

    for epoch in range(args.epochs):
        train_loss = train_epoch_cached(model, train_loader, optimizer, device)
        val_loss, val_corr = eval_epoch_cached(model, val_loader, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_corrs.append(val_corr)

        if val_corr > best_val_corr:
            best_val_corr = val_corr
            epochs_without_improvement = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'area': args.area,
                    'n_neurons': args.n_neurons,
                    'layer_name': layer_name,
                    'backbone': args.backbone,
                    'monkey': args.monkey,
                    'neuron_indices': data['neuron_indices'],
                    'oracle': data['oracle'],
                    'seed': args.seed,
                },
                'epoch': epoch,
                'val_corr': val_corr,
            }, os.path.join(out_dir, 'best_model.pt'))

        else:
            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}: "
                  f"train={train_loss:.4f}, val={val_loss:.4f}, "
                  f"corr={val_corr:.3f} (best={best_val_corr:.3f})")

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch+1} "
                  f"(no improvement for {args.patience} epochs)")
            break

    # Final test
    test_loss, test_corr = eval_epoch_cached(model, test_loader_cached, device)
    print(f"\nTest: loss={test_loss:.4f}, corr={test_corr:.3f}")

    # Save plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, label='train')
    ax1.plot(val_losses, label='val')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss')
    ax1.legend(); ax1.set_title(f'{args.area} ({layer_name}) — Loss')

    ax2.plot(val_corrs, label='val corr')
    ax2.axhline(y=best_val_corr, color='r', ls='--', alpha=0.5,
                label=f'best={best_val_corr:.3f}')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Pearson r')
    ax2.legend(); ax2.set_title(f'{args.area} — Correlation')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_curves.pdf'), dpi=150)
    plt.close()

    # Per-neuron test correlation
    ckpt = torch.load(os.path.join(out_dir, 'best_model.pt'), weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    all_pred, all_target = [], []
    with torch.no_grad():
        for features, responses in test_loader_cached:
            features = features.to(device)
            attn = model._spatial_attention()
            feat_exp = features.unsqueeze(1)
            attn_exp = attn.unsqueeze(0).unsqueeze(2)
            pooled = (feat_exp * attn_exp).sum(dim=(-2, -1))
            w = model.feature_weights.unsqueeze(0)
            pred = (pooled * w).sum(dim=-1) + model.bias
            all_pred.append(pred.cpu())
            all_target.append(responses.cpu())
    all_pred = torch.cat(all_pred)
    all_target = torch.cat(all_target)

    per_neuron = []
    for n in range(args.n_neurons):
        c = torch.corrcoef(torch.stack([all_pred[:, n], all_target[:, n]]))[0, 1].item()
        per_neuron.append(c)
    per_neuron = np.array(per_neuron)

    print(f"Per-neuron test corr: mean={per_neuron.mean():.3f}, "
          f"median={np.median(per_neuron):.3f}, "
          f"range=[{per_neuron.min():.3f}, {per_neuron.max():.3f}]")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(args.n_neurons), per_neuron, alpha=0.7)
    ax.axhline(y=per_neuron.mean(), color='r', ls='--',
               label=f'mean={per_neuron.mean():.3f}')
    ax.set_xlabel('Neuron (sorted by oracle)')
    ax.set_ylabel('Test Pearson r')
    ax.set_title(f'{args.area} ({layer_name}) — Per-neuron prediction')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'per_neuron_correlation.pdf'), dpi=150)
    plt.close()

    print(f"\nSaved to: {out_dir}")


if __name__ == '__main__':
    main()
