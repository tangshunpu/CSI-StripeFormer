"""CSI-StripeFormer for COST2100, following Hu et al., INFOCOM 2023."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["CSIStripeFormer"]


def _conv_bn(cin, cout, kernel, stride=1):
    padding = tuple(k // 2 for k in kernel)
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(cout),
    )


class ACBlock(nn.Module):
    """Aligned square, horizontal and vertical ACNet branches (Fig. 5)."""

    def __init__(self, cin, cout, k, stride):
        super().__init__()
        self.square = _conv_bn(cin, cout, (k, k), stride)
        self.horizontal = _conv_bn(cin, cout, (1, k), stride)
        self.vertical = _conv_bn(cin, cout, (k, 1), stride)

    def forward(self, x):
        return F.leaky_relu(self.square(x) + self.horizontal(x) + self.vertical(x), 0.3)


def _attention(q, k, v, *, scaled):
    # Eq. 10 divides by sqrt(d_k), while Eq. 11 uses unscaled logits.
    if hasattr(F, "scaled_dot_product_attention"):
        if not scaled:
            q = q * (q.size(-1) ** 0.5)
        return F.scaled_dot_product_attention(q, k, v)
    logits = q @ k.transpose(-1, -2)
    if scaled:
        logits = logits * (q.size(-1) ** -0.5)
    return logits.softmax(dim=-1) @ v


class HybridAttention(nn.Module):
    """Self-attention within each stripe, then bidirectional fusion on the patch grid."""

    def __init__(self, dim, heads, width):
        super().__init__()
        self.heads = heads // 2
        self.width = width
        half = dim // 2
        self.qkv = nn.Linear(dim, 3 * dim)
        self.lepe_h = nn.Conv2d(half, half, 3, padding=1, groups=half)
        self.lepe_v = nn.Conv2d(half, half, 3, padding=1, groups=half)
        # Use the same query/key embeddings in the two directions of Eq. 12.
        self.cross_qk = nn.Linear(half, 2 * half)
        self.value_h = nn.Linear(half, half)
        self.value_v = nn.Linear(half, half)
        self.proj = nn.Linear(dim, dim)

    def _heads(self, x):
        b, n, _ = x.shape
        return x.reshape(b, n, self.heads, -1).transpose(1, 2)

    def _stripes(self, qkv, rows, cols, lepe):
        # BHWC -> one sequence per non-overlapping window (rows, cols).
        b, h, w, channels = qkv.shape
        windows = qkv.reshape(b, h // rows, rows, w // cols, cols, channels)
        windows = windows.transpose(2, 3).reshape(-1, rows * cols, channels)
        q, k, v = windows.chunk(3, dim=-1)
        position = lepe(v.reshape(-1, rows, cols, channels // 3).permute(0, 3, 1, 2))
        y = _attention(self._heads(q), self._heads(k), self._heads(v), scaled=True)
        y = y.transpose(1, 2).reshape_as(v) + position.flatten(2).transpose(1, 2)
        # Restore original coordinates before crossing the angular and delay domains.
        y = y.reshape(b, h // rows, w // cols, rows, cols, -1)
        return y.transpose(2, 3).reshape(b, h * w, -1)

    def _cross(self, x1, x2, value):
        q, k = self.cross_qk(x2).chunk(2, dim=-1)
        y = _attention(self._heads(q), self._heads(k), self._heads(value(x1)), scaled=False)
        return x1 + y.transpose(1, 2).reshape_as(x1)

    def forward(self, x):
        b, h, w, dim = x.shape
        horizontal, vertical = self.qkv(x).chunk(2, dim=-1)
        a = self._stripes(horizontal, self.width, w, self.lepe_h)
        d = self._stripes(vertical, h, self.width, self.lepe_v)
        fused = torch.cat((self._cross(a, d, self.value_h), self._cross(d, a, self.value_v)), dim=-1)
        return self.proj(fused).reshape(b, h, w, dim)


class StripeFormerBlock(nn.Module):
    def __init__(self, dim, heads, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = HybridAttention(dim, heads, width)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class StripeFormerLayer(nn.Module):
    def __init__(self, dim, patch, depth, heads, width):
        super().__init__()
        # With output_padding=1, padding 2 (P=4) or 3 (P=2) restores 32x32.
        pad = (8 - patch) // 2
        self.embed = nn.Conv2d(dim, dim, 7, stride=patch, padding=pad)
        self.blocks = nn.Sequential(*(StripeFormerBlock(dim, heads, width) for _ in range(depth)))
        self.restore = nn.ConvTranspose2d(dim, dim, 7, stride=patch, padding=pad, output_padding=1)
        self.local = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        patches = self.embed(x).permute(0, 2, 3, 1)
        features = self.blocks(patches).permute(0, 3, 1, 2)
        return self.local(x) + self.restore(features)


class CSIStripeFormer(nn.Module):
    """Default D=128 model. Encoder and decoder exchange 2048 / CR real values."""

    def __init__(self, reduction: int, scenario: str):
        super().__init__()
        if scenario not in ("in", "out") or reduction not in (4, 8, 16, 32, 64):
            raise ValueError("Expected COST2100 in/out and CR in {4, 8, 16, 32, 64}")
        patch = 4 if scenario == "in" else 2
        c = 512 // reduction
        dim = 128
        self.encoder = nn.Sequential(
            _conv_bn(2, 32, (1, 1)), nn.ReLU(),
            ACBlock(32, 32, 7, 4), ACBlock(32, 64, 5, 1),
            ACBlock(64, 32, 5, 2), ACBlock(32, c, 5, 2),
            nn.Flatten(),
        )
        upsampler = [nn.Unflatten(1, (c, 2, 2))]
        for cin, cout in ((c, 512), (512, 256), (256, 128), (128, dim)):
            upsampler.extend([
                nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1, output_padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.LeakyReLU(0.3),
            ])
        stages = ((2, 2, 1), (2, 4, 2), (6, 8, 4), (2, 16, 8))
        self.decoder = nn.Sequential(
            nn.Sequential(*upsampler),
            *(StripeFormerLayer(dim, patch, *stage) for stage in stages),
            _conv_bn(dim, dim // 2, (3, 3)), nn.LeakyReLU(0.3),
            _conv_bn(dim // 2, 8, (3, 3)), nn.LeakyReLU(0.3),
            _conv_bn(8, 2, (3, 3)), nn.Sigmoid(),
        )
        # Start near the normalized zero channel (0.5) without freezing the scale.
        nn.init.constant_(self.decoder[-2][1].weight, 0.025)

    def forward(self, x):
        return self.decoder(self.encoder(x))
