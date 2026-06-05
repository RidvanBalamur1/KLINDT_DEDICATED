import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


def _build_activation(name: str) -> nn.Module:
    activations = {'relu': nn.ReLU(inplace=True), 'elu': nn.ELU(inplace=True),
                   'softplus': nn.Softplus(), '': nn.Identity()}
    if name not in activations:
        raise ValueError(f"Unknown activation: '{name}'. Choose from {list(activations)}")
    return activations[name]


class _SmoothnessReg:
    """Laplacian smoothness + center-of-mass regularizer for conv kernels [out, in, H, W]."""

    def __init__(self, smoothness: float, center_mass: float):
        self.smoothness = smoothness
        self.center_mass = center_mass
        self._lap = torch.tensor(
            [[0.25, 0.5, 0.25], [0.5, -3.0, 0.5], [0.25, 0.5, 0.25]], dtype=torch.float32
        ).view(1, 1, 3, 3)

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        reg = torch.tensor(0.0, device=w.device)

        if self.smoothness > 0:
            # Flatten to [n_kernels * in_ch, 1, H, W] and apply one Laplacian per patch
            x = w.reshape(-1, 1, w.shape[2], w.shape[3])
            lap = self._lap.to(w.device)                    # [1, 1, 3, 3]
            x_pad = F.pad(x, (1, 1, 1, 1))                 # [n, 1, H+2, W+2]
            x_lap = F.conv2d(x_pad, lap)                    # [n, 1, H, W]
            reg = reg + self.smoothness * (
                x_lap.pow(2).sum((1, 2, 3)) / (x.pow(2).sum((1, 2, 3)) + 1e-8)
            ).sum()

        if self.center_mass > 0:
            sq = w.pow(2).sum(1)          # [B, H, W]
            B, H, W = sq.shape
            y = torch.linspace(0, 1, H, device=w.device).view(1, H, 1)
            x_c = torch.linspace(0, 1, W, device=w.device).view(1, 1, W)
            mass = sq / (sq.sum((1, 2), keepdim=True) + 1e-8)
            cy = (mass * y).sum((1, 2))
            cx = (mass * x_c).sum((1, 2))
            reg = reg + self.center_mass * ((cy - 0.5).pow(2) + (cx - 0.5).pow(2)).mean()

        return reg


class KlindtCore(nn.Module):
    """Single 2-D conv layer with dedicated ON / OFF / Mixed kernels.

    Kernels 0..n_on-1 are initialized positive (ON),
    n_on..n_on+n_off-1 negative (OFF),
    the rest half positive / half negative (Mixed).
    Polarity is only an initialization bias — no constraint is applied during training.
    A per-kernel L2 norm constraint is applied at every forward pass.
    """

    def __init__(
        self,
        in_channels: int,
        kernel_size: int,
        n_on: int,
        n_off: int,
        n_mixed: int,
        activation: str = 'relu',
        smoothness_reg: float = 1e-4,
        center_mass_reg: float = 0.0,
        init_sigma: float = 0.28,
        batch_norm: bool = True,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_on = n_on
        self.n_off = n_off
        self.n_mixed = n_mixed
        n_kernels = n_on + n_off + n_mixed

        self.conv = nn.Conv2d(in_channels, n_kernels, kernel_size, padding=0)
        self._init_weights(init_sigma)

        self.bn = nn.BatchNorm2d(n_kernels, affine=False, momentum=0.02) if batch_norm else nn.Identity()
        self.act = _build_activation(activation)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self._reg = _SmoothnessReg(smoothness_reg, center_mass_reg)

    def _init_weights(self, sigma: float):
        with torch.no_grad():
            w = self.conv.weight          # [n_k, in_ch, H, W]
            _, _, H, W = w.shape
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
            gauss = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
            gauss = gauss / gauss.max()
            scale = 0.01

            noise = torch.randn(self.n_on, w.shape[1], H, W)
            w[:self.n_on] = torch.abs(noise) * gauss * scale

            noise = torch.randn(self.n_off, w.shape[1], H, W)
            w[self.n_on:self.n_on + self.n_off] = -torch.abs(noise) * gauss * scale

            n_mix_on = self.n_mixed // 2
            n_mix_off = self.n_mixed - n_mix_on
            s = self.n_on + self.n_off
            noise = torch.randn(n_mix_on, w.shape[1], H, W)
            w[s:s + n_mix_on] = torch.abs(noise) * gauss * scale
            noise = torch.randn(n_mix_off, w.shape[1], H, W)
            w[s + n_mix_on:] = -torch.abs(noise) * gauss * scale

    def _apply_norm_constraint(self):
        with torch.no_grad():
            norm = self.conv.weight.pow(2).sum((2, 3), keepdim=True).sqrt().clamp(min=1e-5)
            self.conv.weight.data /= norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._apply_norm_constraint()
        x = self.drop(x)
        x = self.conv(x)
        x = self.act(x)
        x = self.bn(x)
        return x

    def regularizer(self) -> torch.Tensor:
        return self._reg(self.conv.weight)


class KlindtReadout(nn.Module):
    """Spatial-mask readout with dedicated ON / OFF / Mixed pathway routing.

    Parameters
    ----------
    mask_size : (H, W)  — spatial dimensions of the core output.

    Internals
    ---------
    masks : [H*W, 3, N]  — one spatial mask per pathway per neuron (abs-constrained).
    on_w  : [n_on,    N] — readout weights for ON pathway (abs-constrained).
    off_w : [n_off,   N] — readout weights for OFF pathway.
    mix_w : [n_mixed, N] — readout weights for Mixed pathway.
    """

    def __init__(
        self,
        n_on: int,
        n_off: int,
        n_mixed: int,
        n_neurons: int,
        mask_size: tuple,
        mask_reg: float = 1e-4,
        weights_reg: float = 1e-3,
        final_relu: bool = True,
    ):
        super().__init__()
        self.n_on = n_on
        self.n_off = n_off
        self.n_mixed = n_mixed
        self.mask_size = mask_size
        self.mask_reg = mask_reg
        self.weights_reg = weights_reg
        self.final_relu = final_relu

        n_px = mask_size[0] * mask_size[1]
        self.masks = nn.Parameter(torch.normal(0, 0.001, (n_px, 3, n_neurons)))

        if n_on > 0:
            self.on_w = nn.Parameter(torch.normal(0, 0.01, (n_on, n_neurons)))
        if n_off > 0:
            self.off_w = nn.Parameter(torch.normal(0, 0.01, (n_off, n_neurons)))
        if n_mixed > 0:
            self.mix_w = nn.Parameter(torch.normal(0, 0.01, (n_mixed, n_neurons)))

        self.bias = nn.Parameter(torch.full((n_neurons,), 0.5)) if final_relu else None

    def _apply_constraints(self):
        with torch.no_grad():
            self.masks.data = torch.abs(self.masks.data)
            if self.n_on > 0:
                self.on_w.data = torch.abs(self.on_w.data)
            if self.n_off > 0:
                self.off_w.data = torch.abs(self.off_w.data)
            if self.n_mixed > 0:
                self.mix_w.data = torch.abs(self.mix_w.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._apply_constraints()
        B = x.shape[0]
        N = self.masks.shape[2]
        out = torch.zeros(B, N, device=x.device)

        on_end = self.n_on
        off_end = on_end + self.n_off

        if self.n_on > 0:
            feat = x[:, :on_end].reshape(B, self.n_on, -1)        # [B, n_on, H*W]
            masked = torch.matmul(feat, self.masks[:, 0, :])       # [B, n_on, N]
            out = out + (masked * self.on_w.unsqueeze(0)).sum(1)

        if self.n_off > 0:
            feat = x[:, on_end:off_end].reshape(B, self.n_off, -1)
            masked = torch.matmul(feat, self.masks[:, 1, :])
            out = out + (masked * self.off_w.unsqueeze(0)).sum(1)

        if self.n_mixed > 0:
            feat = x[:, off_end:].reshape(B, self.n_mixed, -1)
            masked = torch.matmul(feat, self.masks[:, 2, :])
            out = out + (masked * self.mix_w.unsqueeze(0)).sum(1)

        if self.final_relu:
            out = F.softplus(out + self.bias)

        return out

    def regularizer(self) -> torch.Tensor:
        device = self.masks.device
        reg = torch.tensor(0.0, device=device)

        active = [i for i, n in enumerate([self.n_on, self.n_off, self.n_mixed]) if n > 0]
        if active and self.mask_reg > 0:
            reg = reg + self.mask_reg * torch.abs(self.masks[:, active, :]).sum(0).mean()

        if self.weights_reg > 0:
            for w_param in [
                getattr(self, 'on_w', None) if self.n_on > 0 else None,
                getattr(self, 'off_w', None) if self.n_off > 0 else None,
                getattr(self, 'mix_w', None) if self.n_mixed > 0 else None,
            ]:
                if w_param is not None:
                    reg = reg + self.weights_reg * torch.abs(w_param).sum(0).mean()

        return reg


class KlindtModel(nn.Module):
    """Klindt-style CNN with dedicated ON / OFF / Mixed kernel pathways.

    Core → single conv layer (no padding) → BN → ReLU → Dropout
    Readout → three per-neuron spatial masks, each routing to its own kernel group
    """

    def __init__(
        self,
        image_size: int,
        in_channels: int = 1,
        kernel_size: int = 24,
        n_on: int = 2,
        n_off: int = 2,
        n_mixed: int = 0,
        n_neurons: int = 1,
        activation: str = 'relu',
        init_sigma: float = 0.28,
        smoothness_reg: float = 1e-4,
        center_mass_reg: float = 0.0,
        mask_reg: float = 1e-4,
        weights_reg: float = 1e-3,
        batch_norm: bool = True,
        dropout: float = 0.2,
        final_relu: bool = True,
        seed: Optional[int] = 42,
    ):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)

        self.core = KlindtCore(
            in_channels=in_channels,
            kernel_size=kernel_size,
            n_on=n_on, n_off=n_off, n_mixed=n_mixed,
            activation=activation,
            smoothness_reg=smoothness_reg,
            center_mass_reg=center_mass_reg,
            init_sigma=init_sigma,
            batch_norm=batch_norm,
            dropout=dropout,
        )

        with torch.no_grad():
            core_out = self.core(torch.zeros(1, in_channels, image_size, image_size))
        _, _, H, W = core_out.shape

        self.readout = KlindtReadout(
            n_on=n_on, n_off=n_off, n_mixed=n_mixed,
            n_neurons=n_neurons,
            mask_size=(H, W),
            mask_reg=mask_reg,
            weights_reg=weights_reg,
            final_relu=final_relu,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.core(x))

    def regularizer(self) -> torch.Tensor:
        return self.core.regularizer() + self.readout.regularizer()
