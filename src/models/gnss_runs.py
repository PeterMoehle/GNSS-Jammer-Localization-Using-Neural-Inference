import torch
from torch import nn
from torch_geometric.graphgym import init_weights
from torch_geometric.nn import GAT, global_max_pool

from src.models.gnss_flows import make_flow

TRAINING_DEFAULTS = {
    "BATCH_SIZE": 8,
    "LEARNING_RATE": 0.0006703373871168542,
    "WEIGHT_DECAY": 0.00001,
    "NUM_EPOCHS": 10,
}


class GNN(nn.Module):
    def __init__(self, in_channels=7, hidden_channels=128, out_channels=128,
                 num_layers=8, num_heads=4, out_features=3, edge_dim=None,
                 blend=True):
        super().__init__()
        self.blend = blend
        self.gnn = GAT(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            dropout=0.0,
            act="relu",
            heads=num_heads,
            edge_dim=edge_dim,
        )
        self.regressor = nn.Linear(out_channels, out_features)
        self.weight_layer = nn.Sequential(
            nn.Linear(out_channels, out_channels), nn.ReLU(),
            nn.Linear(out_channels, out_channels), nn.ReLU(),
            nn.Linear(out_channels, out_features),
        )
        init_weights(self)

    def pooling(self, x, batch):
        return global_max_pool(x, batch)

    def combine(self, gnn_prediction, graph_representation, data):
        if not self.blend:
            return gnn_prediction, gnn_prediction, torch.ones_like(gnn_prediction)
        weight = torch.sigmoid(self.weight_layer(graph_representation))
        final_prediction = (
            weight * gnn_prediction
            + (1.0 - weight) * data.wcl_pos.float().reshape(-1, 3)
        )
        return gnn_prediction, final_prediction, weight

    def forward(self, data):
        node_features = torch.cat([
            data.x.float(),
            data.rssi.float().reshape(-1, 1),
            data.detected_mask.float().reshape(-1, 1),
            data.dist_to_wcl.float().reshape(-1, 1),
            data.rssi_diff_neighbor.float().reshape(-1, 1),
        ], dim=1)
        x = self.gnn(node_features, data.edge_index, edge_attr=data.edge_attr.float())
        graph_representation = self.pooling(x, data.batch)
        return self.combine(self.regressor(graph_representation), graph_representation, data)


class MapGNN(GNN):
    def __init__(self, **kwargs):
        super().__init__(**{**kwargs, "in_channels": 16})

    def forward(self, data):
        node_features = torch.cat([
            data.x.float(),
            data.rssi.float().reshape(-1, 1),
            data.detected_mask.float().reshape(-1, 1),
            data.dist_to_wcl.float().reshape(-1, 1),
            data.rssi_diff_neighbor.float().reshape(-1, 1),
            data.map_feat.float(),
        ], dim=1)
        x = self.gnn(node_features, data.edge_index, edge_attr=data.edge_attr.float())
        graph_representation = self.pooling(x, data.batch)
        return self.combine(self.regressor(graph_representation), graph_representation, data)


class Gauss:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.log_sigma = nn.Linear(128, 1)

    def pooling(self, x, batch):
        self.graph_representation = super().pooling(x, batch)
        return self.graph_representation

    def sigma(self, data):
        return torch.exp(self.log_sigma(self.graph_representation)).clamp(1e-3, 10.0)


class GaussGNN(Gauss, GNN):
    pass


class MapGaussGNN(Gauss, MapGNN):
    pass


class FlowHead:
    def __init__(self, flow, **kwargs):
        super().__init__(**kwargs)
        self.flow = make_flow(flow, 128)

    def pooling(self, x, batch):
        self.graph_representation = super().pooling(x, batch)
        return self.graph_representation


class FlowGNN(FlowHead, GNN):
    pass


class MapFlowGNN(FlowHead, MapGNN):
    pass