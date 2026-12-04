import warnings
from types import NoneType

import torch
import torch.nn.functional as F
from torch import nn
from torch._tensor import Tensor
from torch.nn import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch_geometric.graphgym import init_weights
from torch_geometric.nn import (
    GAT,
    GCN,
    MLP,
    PNA,
    AttentionalAggregation,
    GATConv,
    global_max_pool,
)
from torch_geometric.nn.aggr.attention import AttentionalAggregation

warnings.filterwarnings('ignore', category=UserWarning)

import math

from torch_geometric.nn import global_mean_pool

from src.prototypes.heatmap.settings import settings


STRIDE = 4
FEAT_DIM = 9
MAP_CHANNELS = 3


class FourierFeatures(nn.Module):
    def __init__(self, n_freqs=8):
        super().__init__()
        self.register_buffer(
            "freqs", math.pi * 2.0 ** torch.arange(n_freqs), persistent=False
        )
        self.out_dim = 2 + 4 * n_freqs

    def forward(self, xy):
        angles = xy.unsqueeze(-1) * self.freqs
        return torch.cat(
            [xy, angles.sin().flatten(-2), angles.cos().flatten(-2)], dim=-1
        )


class SensorEncoder(nn.Module):
    """Permutation-invariant encoder for sensor features."""

    def __init__(self, feat_dim, d_model, n_layers, n_heads, dropout):
        super().__init__()
        self.ff = FourierFeatures()
        self.inp = nn.Sequential(
            nn.Linear(self.ff.out_dim + feat_dim - 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.tf = nn.TransformerEncoder(
            layer, n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, feats, valid):
        encoded_xy = self.ff(feats[..., :2])
        h = self.inp(torch.cat([encoded_xy, feats[..., 2:]], dim=-1))
        return self.norm(self.tf(h, src_key_padding_mask=~valid))


class DistanceRBF(nn.Module):
    """Log-distance radial basis features between grid cells and sensors."""

    def __init__(self, n_rbf=8, d_min=0.01, d_max=2.0):
        super().__init__()
        centers = torch.linspace(math.log(d_min), math.log(d_max), n_rbf)
        self.register_buffer("centers", centers, persistent=False)
        self.width = float(centers[1] - centers[0])

    def forward(self, cell_xy, sensor_xy):
        diff = cell_xy[None, :, None, :] - sensor_xy[:, None, :, :].float()
        distance = (diff.pow(2).sum(-1) + 1e-8).sqrt()
        scaled = (torch.log(distance.unsqueeze(-1) + 1e-3) - self.centers) / self.width
        return torch.exp(-0.5 * scaled * scaled)


class BiasedCrossAttention(nn.Module):
    """Grid queries attend to sensor tokens with learned distance bias."""

    def __init__(self, d_q, d_kv, n_heads, n_rbf):
        super().__init__()
        self.heads, self.head_dim = n_heads, d_q // n_heads
        self.q = nn.Linear(d_q, d_q)
        self.k = nn.Linear(d_kv, d_q)
        self.v = nn.Linear(d_kv, d_q)
        self.o = nn.Linear(d_q, d_q)
        self.bias = nn.Linear(n_rbf, n_heads)

    def forward(self, grid_tokens, sensor_tokens, rbf, pad_bias):
        batch_size, cells, _ = grid_tokens.shape
        sensors = sensor_tokens.shape[1]
        q = self.q(grid_tokens).view(
            batch_size, cells, self.heads, self.head_dim
        ).transpose(1, 2)
        k = self.k(sensor_tokens).view(
            batch_size, sensors, self.heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(sensor_tokens).view(
            batch_size, sensors, self.heads, self.head_dim
        ).transpose(1, 2)
        bias = self.bias(rbf).permute(0, 3, 1, 2) + pad_bias
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        attended = attended.transpose(1, 2).reshape(batch_size, cells, -1)
        return self.o(attended)


class FusionBlock(nn.Module):
    def __init__(self, d, d_kv, n_heads, n_rbf, dilation):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.xattn = BiasedCrossAttention(d, d_kv, n_heads, n_rbf)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )
        self.conv = nn.Sequential(
            nn.Conv2d(d, d, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, d),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GroupNorm(8, d),
        )

    def forward(self, grid_tokens, sensor_tokens, rbf, pad_bias, height, width):
        grid_tokens = grid_tokens + self.xattn(
            self.norm1(grid_tokens), sensor_tokens, rbf, pad_bias
        )
        grid_tokens = grid_tokens + self.ffn(self.norm2(grid_tokens))
        batch_size, _, channels = grid_tokens.shape
        grid = grid_tokens.transpose(1, 2).reshape(
            batch_size, channels, height, width
        )
        grid = grid + self.conv(grid)
        return grid.flatten(2).transpose(1, 2)


class JammerHeatmapNet(nn.Module):
    """Map-conditioned sensor-set model predicting an XY posterior heatmap."""

    def __init__(self, grid_hw=(333, 333), cell_norm=0.006, feat_dim=FEAT_DIM,
                 map_channels=MAP_CHANNELS, d_model=128, d_grid=64, n_heads=4,
                 n_enc_layers=4, n_dec_blocks=4, n_rbf=8, dropout=0.1,
                 mask_non_free=True):
        super().__init__()
        height, width = grid_hw
        self.H, self.W = height, width
        self.Hp = math.ceil(height / STRIDE) * STRIDE
        self.Wp = math.ceil(width / STRIDE) * STRIDE
        self.Hl, self.Wl = self.Hp // STRIDE, self.Wp // STRIDE
        self.cell_lr_norm = STRIDE * cell_norm
        self.mask_non_free = mask_non_free

        xs = (torch.arange(self.Wp) - (width - 1) / 2) * cell_norm
        ys = (torch.arange(self.Hp) - (height - 1) / 2) * cell_norm
        x_low = xs.view(-1, STRIDE).mean(1)
        y_low = ys.view(-1, STRIDE).mean(1)
        grid_x, grid_y = torch.meshgrid(x_low, y_low, indexing="xy")
        self.register_buffer(
            "cell_xy", torch.stack([grid_x, grid_y], -1).reshape(-1, 2),
            persistent=False,
        )

        self.sensor_enc = SensorEncoder(feat_dim, d_model, n_enc_layers, n_heads, dropout)
        self.rbf = DistanceRBF(n_rbf)
        self.ff = FourierFeatures()
        self.pos = nn.Linear(self.ff.out_dim, d_grid)
        self.stem = nn.Sequential(
            nn.Conv2d(map_channels * STRIDE ** 2, d_grid, 3, padding=1),
            nn.GroupNorm(8, d_grid), nn.GELU(),
            nn.Conv2d(d_grid, d_grid, 3, padding=1),
        )
        dilation = [1, 2, 4, 8, 1, 2, 4, 8]
        self.blocks = nn.ModuleList(
            FusionBlock(d_grid, d_model, n_heads, n_rbf, dilation[i % len(dilation)])
            for i in range(n_dec_blocks)
        )
        self.head = nn.Sequential(
            nn.Conv2d(d_grid, d_grid, 3, padding=1),
            nn.GroupNorm(8, d_grid), nn.GELU(), nn.Conv2d(d_grid, 3, 1),
        )

    def forward(self, sensor_feats, sensor_valid, map_in):
        batch_size = sensor_feats.shape[0]
        padded_map = F.pad(
            map_in, (0, self.Wp - self.W, 0, self.Hp - self.H)
        )
        free_low = F.max_pool2d(padded_map[:, :1], STRIDE) > 0.5
        grid = self.stem(F.pixel_unshuffle(padded_map, STRIDE))
        grid = grid.flatten(2).transpose(1, 2) + self.pos(self.ff(self.cell_xy))
        sensors = self.sensor_enc(sensor_feats, sensor_valid)
        with torch.autocast(device_type=map_in.device.type, enabled=False):
            rbf = self.rbf(self.cell_xy, sensor_feats[..., :2])
        pad_bias = (~sensor_valid).float()[:, None, None, :] * -1e4

        for block in self.blocks:
            grid = block(grid, sensors, rbf, pad_bias, self.Hl, self.Wl)

        output = self.head(
            grid.transpose(1, 2).reshape(batch_size, -1, self.Hl, self.Wl)
        ).float()
        logits = output[:, 0]
        if self.mask_non_free:
            logits = logits.masked_fill(~free_low[:, 0], -1e4)
        return {"logits": logits, "offsets": output[:, 1:3], "free_lr": free_low[:, 0]}


def jammer_loss(out, target_xy, model: JammerHeatmapNet, sigma_norm,
                offset_weight=2.0, offset_radius=2.0):
    """Gaussian soft-label cross-entropy plus local offset regression."""
    logits = out["logits"].flatten(1)
    delta = target_xy[:, None, :] - model.cell_xy[None]
    distance_squared = delta.pow(2).sum(-1)
    target = torch.exp(-distance_squared / (2 * sigma_norm ** 2))
    target = target * out["free_lr"].flatten(1)
    target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
    ce = -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()

    offsets = out["offsets"].flatten(2).transpose(1, 2)
    offset_target = delta / model.cell_lr_norm
    weights = (distance_squared.sqrt() / model.cell_lr_norm <= offset_radius).float()
    offset_loss = (
        F.smooth_l1_loss(offsets, offset_target, reduction="none").sum(-1) * weights
    ).sum() / weights.sum().clamp_min(1.0)
    return ce + offset_weight * offset_loss, {"ce": ce.item(), "off": offset_loss.item()}


@torch.no_grad()
def decode_heatmap(out, model: JammerHeatmapNet, window=1):
    """Decode the peak posterior and refine it with nearby cell offsets."""
    probabilities = F.softmax(out["logits"].flatten(1), dim=-1)
    peak = probabilities.argmax(-1)
    cells = probabilities.shape[1]
    y = torch.arange(cells, device=probabilities.device) // model.Wl
    x = torch.arange(cells, device=probabilities.device) % model.Wl
    near_peak = (
        ((y[None] - (peak // model.Wl)[:, None]).abs() <= window)
        & ((x[None] - (peak % model.Wl)[:, None]).abs() <= window)
    )
    weights = probabilities * near_peak
    confidence = weights.sum(-1)
    weights = weights / confidence.clamp_min(1e-8).unsqueeze(-1)
    points = (
        model.cell_xy[None]
        + out["offsets"].flatten(2).transpose(1, 2) * model.cell_lr_norm
    )
    return {
        "pos": (weights.unsqueeze(-1) * points).sum(1),
        "conf": confidence,
        "prob": probabilities,
    }
