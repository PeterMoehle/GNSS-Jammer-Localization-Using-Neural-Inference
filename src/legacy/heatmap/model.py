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


def sinusoidal_timestep_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=t.dtype)
        / max(half - 1, 1)
    )
    angles = t.unsqueeze(-1) * freqs
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class FlowGNN(nn.Module):
    """Graph encoder + velocity MLP for flow-matching jammer coordinate prediction.

    `forward(data, y_t, t)` returns the predicted velocity vector field `pred_v`
    for noisy/interpolated coordinates `y_t` at flow time `t` in [0, 1].
    """

    def __init__(
        self,
        in_channels: int = 5,  # sensor XYZ (3) + rssi (1) + detected_mask (1)
        hidden_channels: int = settings.HIDDEN_CHANNELS,
        num_heads: int = settings.NUM_HEADS,
        num_layers: int = settings.NUM_LAYERS,
        dropout_rate: float = settings.DROPOUT_RATE,
        coord_dim: int = settings.OUT_FEATURES,
        t_dim: int = 32,
        pos_mean: torch.Tensor | None = None,
        pos_std: torch.Tensor | None = None,
    ):
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        self.coord_dim = coord_dim
        self.t_dim = t_dim

        self.register_buffer(
            "pos_mean",
            torch.zeros(coord_dim) if pos_mean is None else pos_mean.clone().float(),
        )
        self.register_buffer(
            "pos_std",
            torch.ones(coord_dim) if pos_std is None else pos_std.clone().float(),
        )

        self.convs = nn.ModuleList()
        curr_in = in_channels
        for _ in range(num_layers):
            self.convs.append(
                GATConv(
                    in_channels=curr_in,
                    out_channels=hidden_channels,
                    heads=num_heads,
                    concat=False,
                    edge_dim=5,
                    dropout=dropout_rate,
                )
            )
            curr_in = hidden_channels

        self.dropout = nn.Dropout(dropout_rate)

        cond_dim = 2 * hidden_channels
        self.velocity_net = nn.Sequential(
            nn.Linear(coord_dim + cond_dim + t_dim, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, coord_dim),
        )

    def encode_graph(self, data) -> torch.Tensor:
        sensor_pos = data.x.float().clone()
        sensor_pos[:, : self.coord_dim] = (
            sensor_pos[:, : self.coord_dim] - self.pos_mean
        ) / self.pos_std

        node_features = torch.cat(
            [
                sensor_pos,
                data.rssi.float().reshape(-1, 1),
                data.detected_mask.float().reshape(-1, 1),
            ],
            dim=1,
        )

        h = node_features
        for conv in self.convs:
            h = self.dropout(
                torch.relu(conv(h, data.edge_index, edge_attr=data.edge_attr.float()))
            )

        return torch.cat(
            [global_max_pool(h, data.batch), global_mean_pool(h, data.batch)],
            dim=-1,
        )

    def forward(self, data, y_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            data: PyG batch with x, rssi, detected_mask, edge_index, edge_attr, batch.
            y_t: Interpolated normalized coordinates, shape (B, coord_dim) or (B, M, coord_dim).
            t: Flow time in [0, 1], shape (B,) or (B, M).

        Returns:
            pred_v: Predicted velocity with the same shape as `y_t`.
        """
        cond = self.encode_graph(data)
        if y_t.ndim == 3:
            cond = cond.unsqueeze(1).expand(-1, y_t.size(1), -1)

        t_emb = sinusoidal_timestep_embedding(t, self.t_dim)
        return self.velocity_net(torch.cat([y_t, cond, t_emb], dim=-1))

    def normalize_pos(self, pos_meters: torch.Tensor) -> torch.Tensor:
        return (pos_meters - self.pos_mean) / self.pos_std

    def denormalize_pos(self, pos_norm: torch.Tensor) -> torch.Tensor:
        return pos_norm * self.pos_std + self.pos_mean
class TimestepGNN(nn.Module):
    """Graph encoder plus GRU for per-timestep jammer XY prediction.

    Expects a PyG Batch made from complete episodes:
      x:             (B * N, 3)      sensor XYZ
      rssi:          (B * T, N)      RSSI, one row per episode/timestep
      detected_mask: (B * T, N)      detection flags
      edge_index:    (2, total_edges)
      edge_attr:     (total_edges, 5)
      batch:         (B * N,)        node-to-episode assignments

    Returns:
      predictions: (B, T, 2)
      hidden:       (1, B, hidden_channels), usable as the next call's state
    """

    def __init__(
        self,
        in_channels: int = settings.IN_CHANNELS,  # sensor XYZ + RSSI + detection flag
        hidden_channels: int = settings.HIDDEN_CHANNELS,
        num_heads: int = settings.NUM_HEADS,
        num_gnn_layers: int = settings.NUM_LAYERS,
        dropout_rate: float = settings.DROPOUT_RATE,
        out_features: int = settings.OUT_FEATURES,  # predict XY
    ):
        super().__init__()

        if num_gnn_layers < 1:
            raise ValueError("num_gnn_layers must be at least 1")

        self.gnn_layers = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.gnn_layers.append(
                GATConv(
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    heads=num_heads,
                    concat=False,
                    edge_dim=5,
                    dropout=dropout_rate,
                )
            )
            in_channels = hidden_channels

        self.gru = nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            batch_first=True,
        )
        self.regressor = nn.Linear(hidden_channels, out_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, data, hidden=None):
        batch_size = int(data.num_graphs)

        # PyG concatenates episode tensors along dimension 0. Recover B, T, N.
        num_sensors = int(data.x.size(0) // batch_size)
        if data.rssi.size(0) % batch_size != 0:
            raise ValueError("RSSI rows must contain the same number of timesteps per episode")

        num_steps = int(data.rssi.size(0) // batch_size)
        rssi = data.rssi.float().reshape(batch_size, num_steps, num_sensors)
        detected = data.detected_mask.float().reshape(
            batch_size, num_steps, num_sensors
        )

        # Encode each time step using the same graph network weights.
        timestep_embeddings = []
        for timestep in range(num_steps):
            current_rssi = rssi[:, timestep, :].reshape(-1, 1)
            current_detected = detected[:, timestep, :].reshape(-1, 1)

            node_features = torch.cat(
                [
                    data.x.float(),
                    current_rssi,
                    current_detected,
                ],
                dim=1,
            )

            node_embeddings = node_features
            for layer in self.gnn_layers:
                node_embeddings = self.dropout(
                    torch.relu(
                        layer(
                            node_embeddings,
                            data.edge_index,
                            edge_attr=data.edge_attr.float(),
                        )
                    )
                )

            graph_embedding = global_max_pool(node_embeddings, data.batch)
            timestep_embeddings.append(graph_embedding)

        sequence = torch.stack(timestep_embeddings, dim=1)  # (B, T, hidden)
        temporal_embeddings, hidden = self.gru(sequence, hidden)
        predictions = self.regressor(temporal_embeddings)  # (B, T, 2)

        return predictions, hidden


class GNN(torch.nn.Module):
    """
    GNN class to predict jammer coordinates based on network data.

    This GNN model can be configured to use various types of graph convolutional layers, including
    Multi-Layer Perceptrons (MLP), Graph Convolutional Network (GCN), Graph Attention Network (GAT),
    and Principal Neighbors Aggregation (PNA). The model architecture includes configurable dropout
    and fully connected layers for regression of the target features.

    Args:
        in_channels (int): Number of input features per node.
        dropout_rate (float): Dropout rate used for regularization to prevent overfitting.
        num_heads (int): Number of attention heads in GAT layers, used only if GAT is selected as model_type.
        model_type (str): Type of GNN to use ('MLP', 'GCN', 'GAT', 'GATv2', 'PNA').
        hidden_channels (int): Number of hidden units in each GNN layer.
        out_channels (int): Number of output features from the last GNN layer before regression.
        num_layers (int): Number of layers in the GNN.
        act (str, optional): Activation function to use (default 'relu').
        norm (str, optional): Type of normalization layer to use, if any (default None).
        deg (np.ndarray, optional): Degree information for nodes, used only in PNA for scalable aggregations (default None).

    Attributes:
        gnn (torch.nn.Module): The graph neural network module, varies based on the `model_type`.
        regressor (torch.nn.Linear): Linear layer to regress the graph-level features to target outputs.
        weight_layer (torch.nn.Sequential): MLP for L_adapt confidence vector output.
        dropout (torch.nn.Dropout): Dropout layer applied to the outputs of the GNN.

    Methods:
        forward(input): Defines the forward pass of the model using input data.
    """
    def __init__(
        self, 
        in_channels: int = settings.IN_CHANNELS, 
        out_features: int = settings.OUT_FEATURES,
        dropout_rate: float = settings.DROPOUT_RATE,
        num_heads: int = settings.NUM_HEADS,
        model_type: str = settings.MODEL_TYPE,
        hidden_channels: int = settings.HIDDEN_CHANNELS,
        out_channels: int = settings.OUT_CHANNELS,
        num_layers: int = settings.NUM_LAYERS,
        act: str='relu', 
        norm: str|NoneType=None, deg=None
    ):
        super().__init__()

        # Model definitions
        self.gnn: MLP | GCN | GAT | PNA

        if model_type == 'MLP':
            self.gnn = MLP(in_channels=in_channels, hidden_channels=hidden_channels, out_channels=out_channels, num_layers=num_layers, dropout=0.0, act=act, norm=norm)
        elif model_type == 'GCN':
            self.gnn = GCN(in_channels=in_channels, hidden_channels=hidden_channels, out_channels=out_channels, num_layers=num_layers, dropout=0.0, act=act, norm=norm)
        elif model_type in ['GAT', 'GATv2']:
            self.gnn = GAT(in_channels=in_channels, hidden_channels=hidden_channels, out_channels=out_channels, num_layers=num_layers, dropout=0.0, act=act, norm=norm, heads=num_heads, v2='v2' in model_type)
        elif model_type == 'PNA':
            self.gnn = PNA(in_channels=in_channels, hidden_channels=hidden_channels, out_channels=out_channels, num_layers=num_layers,aggregators=['mean', 'max', 'std'], scalers=['identity'], dropout=0.0, act=act, norm=None, deg=deg, jk=None)

        self.attention_pool: AttentionalAggregation = AttentionalAggregation(gate_nn=Linear(out_channels, 1))
        # Linear layer to regress the graph-level features to target outputs
        self.regressor: Linear = Linear(in_features=out_channels, out_features=out_features)

        # MLP for L_adapt confidence vector output
        self.weight_layer: nn.Sequential = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_features)
        )

        # Dropout
        self.dropout: Dropout = torch.nn.Dropout(dropout_rate)

        # Initialize weights
        init_weights(self)

    def pooling(self, x, batch) -> Tensor:
        """Apply max pooling method."""
        return global_max_pool(x, batch)

    def forward(self, data):
        # Each snapshot contains one timestep per graph.
        # PyG batches node-wise fields as [batch_size * num_sensors].
        node_features = torch.cat(
            [
                data.x.float(),                                  # [B*N, 3]
                data.rssi.float().reshape(-1, 1),                # [B*N, 1]
                data.detected_mask.float().reshape(-1, 1),       # [B*N, 1]
                data.dist_to_wcl.float().reshape(-1, 1),         # [B*N, 1]
                data.rssi_diff_neighbor.float().reshape(-1, 1), # [B*N, 1]
            ],
            dim=1,
        )

        if node_features.size(1) != 7:
            raise RuntimeError(
                f"Expected 7 node features, got {node_features.shape}"
            )

        x = self.gnn(
            node_features,
            data.edge_index,
            edge_attr=data.edge_attr.float(),
        )

        graph_representation = self.pooling(x, data.batch)

        gnn_prediction = self.regressor(graph_representation)

        weight = torch.sigmoid(
            self.weight_layer(graph_representation)
        )

        # Batched graph-level WCL prior and target.
        wcl_pred = data.wcl_pos.float().reshape(-1, 3)

        final_prediction = (
            weight * gnn_prediction
            + (1.0 - weight) * wcl_pred
        )

        return gnn_prediction, final_prediction, weight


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
