import glob
import math
import os

import h5py
import lightning.pytorch as pl
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

SCALE = 100.0
SENSITIVITY_DBM = -110.0
BLOCK_M = 2.0
RAY_M = 60.0
RAY_DIRECTIONS = np.stack(
    [np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], 1
).astype(np.float32)


def weighted_centroid(sensors, rssi, detected, exponent=1.0, top_k=None):
    power = np.where(detected, 10 ** (exponent * rssi.astype(np.float64) / 10), 0.0)
    if top_k is not None:
        threshold = np.sort(power, -1)[..., -top_k][..., None]
        power = np.where(power >= threshold, power, 0.0)
    total = power.sum(-1, keepdims=True)
    weights = np.divide(power, total, out=np.zeros_like(power), where=total > 0)
    estimate = (weights[..., None] * sensors[:, None]).sum(2)
    empty = total[..., 0] == 0
    estimate[empty] = np.broadcast_to(sensors.mean(1)[:, None], estimate.shape)[empty]
    return estimate.astype(np.float32)


def _obstacles(height, free, sensors, x0, y0, resolution):
    from scipy.ndimage import distance_transform_edt

    ground = free.copy()
    ground[
        np.clip(np.round((sensors[:, 1] - y0) / resolution).astype(int), 0, free.shape[0] - 1),
        np.clip(np.round((sensors[:, 0] - x0) / resolution).astype(int), 0, free.shape[1] - 1),
    ] = True
    nearest = distance_transform_edt(~ground, return_distances=False, return_indices=True)
    return height - height[tuple(nearest)] > BLOCK_M


def _blocked(points, targets, obstacle, x0, y0, resolution, samples=64):
    t = np.linspace(0.0, 1.0, samples + 2)[1:-1].astype(np.float32)
    path = points[:, None, None] + t[None, None, :, None] * (
        targets[None, :, None] - points[:, None, None]
    )
    ix = np.clip(np.round((path[..., 0] - x0) / resolution).astype(int), 0, obstacle.shape[1] - 1)
    iy = np.clip(np.round((path[..., 1] - y0) / resolution).astype(int), 0, obstacle.shape[0] - 1)
    return obstacle[iy, ix]


def _map_features(sensors, anchors, obstacle, x0, y0, resolution):
    line_of_sight = ~_blocked(sensors, anchors, obstacle, x0, y0, resolution).any(-1)
    steps = np.arange(1, int(RAY_M / 1.5) + 1, dtype=np.float32) * 1.5
    points = sensors[:, None, None] + steps[None, None, :, None] * RAY_DIRECTIONS[None, :, None]
    ix = np.clip(np.round((points[..., 0] - x0) / resolution).astype(int), 0, obstacle.shape[1] - 1)
    iy = np.clip(np.round((points[..., 1] - y0) / resolution).astype(int), 0, obstacle.shape[0] - 1)
    hits = obstacle[iy, ix]
    first_hit = np.where(hits.any(-1), steps[hits.argmax(-1)], RAY_M) / RAY_M
    return np.concatenate(
        [line_of_sight.T[..., None], np.broadcast_to(first_hit[None], (len(anchors),) + first_hit.shape)],
        -1,
    ).astype(np.float32)


def _read_file(path, stride, with_map):
    with h5py.File(path, "r") as file:
        data = {
            "sens": file["sensors/positions"][:].astype(np.float32),
            "jam": file["jammer/positions"][:, ::stride].astype(np.float32),
            "rssi": file["measurements/rssi_dbm_clamped"][:, ::stride].astype(np.float32),
            "det": file["measurements/detected_mask"][:, ::stride].astype(bool),
            "ei": file["graph/edge_index"][:],
            "ea": file["graph/edge_attr"][:].astype(np.float32),
            "ptr": file["graph/edge_ptr"][:],
        }
        if with_map:
            height = file["map/surface_height_m"][:]
            free = file["map/free"][:].astype(bool)
            xs, ys = file["map/x_m"][:], file["map/y_m"][:]
            if xs.ndim == 1:
                height, free, xs, ys = height[None], free[None], xs[None], ys[None]
            resolution = float(xs[0, 1] - xs[0, 0])
            data["map_raw"] = (height, free, xs, ys, resolution)
    data["wcl"] = weighted_centroid(data["sens"], data["rssi"], data["det"])
    return data


def load_city(data_dir, city, stride, with_map=False):
    paths = sorted(
        path for path in glob.glob(os.path.join(data_dir, f"*{city}*.h5"))
        if ".partial." not in path
    )
    if not paths or any("(" in path for path in paths):
        raise FileNotFoundError(f"Invalid data files for {city} in {data_dir}: {paths}")
    parts = [_read_file(path, stride, with_map) for path in paths]
    if len(parts) == 1:
        data = parts[0]
    else:
        offsets = np.cumsum([0] + [part["ptr"][-1] for part in parts[:-1]])
        data = {
            key: np.concatenate([part[key] for part in parts])
            for key in parts[0]
            if key not in ("ei", "ptr", "map_raw")
        }
        data["ei"] = np.concatenate([part["ei"] for part in parts], 1)
        data["ptr"] = np.concatenate(
            [parts[0]["ptr"][:1]]
            + [part["ptr"][1:] + offset for part, offset in zip(parts, offsets)]
        )
        if with_map:
            data["map_raw"] = tuple(
                np.concatenate([part["map_raw"][index] for part in parts])
                if index < 4 else parts[0]["map_raw"][index]
                for index in range(5)
            )
    sensor_count = data["sens"].shape[1]
    differences = np.zeros_like(data["rssi"])
    for episode in range(len(data["sens"])):
        edges = data["ei"][:, data["ptr"][episode] : data["ptr"][episode + 1]]
        counts = np.maximum(np.bincount(edges[0], minlength=sensor_count), 1)
        neighbors = np.zeros((sensor_count, data["rssi"].shape[1]), np.float32)
        np.add.at(neighbors, edges[0], data["rssi"][episode][:, edges[1]].T)
        differences[episode] = data["rssi"][episode] - neighbors.T / counts
    data["diff"] = differences
    data["name"] = city
    if with_map:
        height, free, xs, ys, resolution = data.pop("map_raw")
        features = []
        for episode in range(len(data["sens"])):
            map_index = min(episode, len(height) - 1)
            x0, y0 = float(xs[map_index, 0]), float(ys[map_index, 0])
            obstacle = _obstacles(
                height[map_index], free[map_index], data["sens"][episode],
                x0, y0, resolution,
            )
            features.append(_map_features(
                data["sens"][episode][:, :2], data["wcl"][episode][:, :2],
                obstacle, x0, y0, resolution,
            ))
        data["mf"] = np.stack(features)
    return data


def _tune_wcl(train_sets):
    best = None
    for exponent in (0.5, 0.75, 1.0, 1.5):
        for top_k in (2, 3, 4, 6, None):
            errors = []
            for data, episodes in train_sets:
                prediction = weighted_centroid(
                    data["sens"][episodes], data["rssi"][episodes],
                    data["det"][episodes], exponent, top_k,
                )[..., :2]
                errors.append(np.linalg.norm(prediction - data["jam"][episodes][..., :2], axis=-1).ravel())
            mae = float(np.concatenate(errors).mean())
            if best is None or mae < best[0]:
                best = (mae, exponent, top_k)
    return best


def build_graphs(data, episodes, mode, anchors, relative_rssi):
    graphs = []
    for episode in episodes:
        sensors = data["sens"][episode]
        edge_attr = data["ea"][data["ptr"][episode] : data["ptr"][episode + 1]]
        edge_index = data["ei"][:, data["ptr"][episode] : data["ptr"][episode + 1]]
        map_features = data["mf"][episode] if mode == "map" else None
        for timestep in range(data["jam"].shape[1]):
            anchor = anchors[episode, timestep]
            jammer = data["jam"][episode, timestep]
            rssi = data["rssi"][episode, timestep]
            distance = np.linalg.norm(sensors - anchor, axis=-1)
            rssi_feature = (rssi - rssi.max()) / 20 if relative_rssi else (rssi - SENSITIVITY_DBM) / 20
            if mode == "asis":
                graph = Data(
                    x=torch.from_numpy(sensors), rssi=torch.from_numpy(rssi),
                    dist_to_wcl=torch.from_numpy(distance),
                    rssi_diff_neighbor=torch.from_numpy(data["diff"][episode, timestep]),
                    edge_attr=torch.from_numpy(edge_attr), wcl_pos=torch.from_numpy(anchor)[None],
                    y_pos=torch.from_numpy(jammer)[None],
                )
            else:
                relative = (sensors - anchor) / SCALE
                relative[:, 2] = 0
                graph = Data(
                    x=torch.from_numpy(relative), rssi=torch.from_numpy(rssi_feature.astype(np.float32)),
                    dist_to_wcl=torch.from_numpy(distance / SCALE),
                    rssi_diff_neighbor=torch.from_numpy(data["diff"][episode, timestep] / 10),
                    edge_attr=torch.from_numpy(edge_attr / SCALE),
                    wcl_pos=torch.zeros(1, 3), y_pos=torch.from_numpy((jammer - anchor) / SCALE)[None],
                )
            graph.detected_mask = torch.from_numpy(data["det"][episode, timestep].astype(np.uint8))
            if map_features is not None:
                graph.map_feat = torch.from_numpy(map_features[timestep])
            graph.edge_index = torch.from_numpy(edge_index).long()
            graph.anchor_abs = torch.from_numpy(anchor)[None]
            graph.wcl_abs = torch.from_numpy(data["wcl"][episode, timestep])[None]
            graph.tuned_abs = torch.from_numpy(data["tuned"][episode, timestep])[None]
            graph.jam_abs = torch.from_numpy(jammer)[None]
            graphs.append(graph)
    return graphs


def augment_batch(batch, quarter_turns):
    count, device = batch.num_graphs, batch.x.device
    rotations = torch.randint(0, 4, (count,), device=device)
    angle = rotations * (math.pi / 2) if quarter_turns else torch.rand(count, device=device) * 2 * math.pi
    flip = torch.where(torch.rand(count, device=device) < 0.5, -1.0, 1.0)
    cosine, sine = torch.cos(angle), torch.sin(angle)
    if quarter_turns:
        directions = torch.arange(8, device=device)[None]
        graph_rotation = rotations[batch.batch][:, None]
        graph_flip = flip[batch.batch][:, None].long()
        source = (graph_flip * (directions - 2 * graph_rotation)) % 8
        batch.map_feat = torch.cat([batch.map_feat[:, :1], torch.gather(batch.map_feat[:, 1:], 1, source)], 1)

    def rotate(values, graph_index):
        x, y = values[:, 0], values[:, 1] * flip[graph_index]
        transformed = values.clone()
        transformed[:, 0] = cosine[graph_index] * x - sine[graph_index] * y
        transformed[:, 1] = sine[graph_index] * x + cosine[graph_index] * y
        return transformed

    batch.x = rotate(batch.x, batch.batch)
    batch.edge_attr = rotate(batch.edge_attr, batch.batch[batch.edge_index[0]])
    batch.y_pos = rotate(batch.y_pos, torch.arange(count, device=device))
    return batch


class GNSSGraphDataModule(pl.LightningDataModule):
    """Prepare the stable HDF5 graph datasets used by the server runner."""

    def __init__(self, data_dir, train_cities, test_cities, stride=2, layouts=4000,
                 val_layouts=1000, mode="offset", anchor="wcl", relative_rssi=False,
                 batch_size=8, workers=1):
        super().__init__()
        self.data_dir = os.path.expanduser(data_dir)
        self.train_cities = train_cities.split(",") if isinstance(train_cities, str) else list(train_cities)
        self.test_cities = test_cities.split(",") if isinstance(test_cities, str) else list(test_cities)
        self.stride, self.layouts, self.val_layouts = stride, layouts, val_layouts
        self.mode, self.anchor, self.relative_rssi = mode, anchor, relative_rssi
        self.batch_size, self.workers = batch_size, workers
        self.train_graphs, self.val_graphs, self.test_graphs = [], [], []
        self.test_city_names = []
        self.wcl_tuning = None

    def setup(self, stage=None):
        if self.train_graphs or self.val_graphs:
            return
        with_map = self.mode == "map"
        train_sets, val_sets = [], []
        for city in self.train_cities:
            data = load_city(self.data_dir, city, self.stride, with_map)
            permutation = np.random.default_rng(42).permutation(len(data["sens"]))
            val_count = max(1, min(self.val_layouts, len(permutation) // 5))
            train_sets.append((data, np.sort(permutation[val_count:][:self.layouts])))
            val_sets.append((data, np.sort(permutation[:val_count])))
        test_data = [load_city(self.data_dir, city, self.stride, with_map)
                     for city in self.test_cities if city]
        mae, exponent, top_k = self.wcl_tuning = _tune_wcl(train_sets)
        print(f"Tuned WCL: exponent={exponent}, top_k={top_k}, train MAE={mae:.2f} m")
        for data in [part for part, _ in train_sets] + [part for part, _ in val_sets] + test_data:
            data["tuned"] = weighted_centroid(data["sens"], data["rssi"], data["det"], exponent, top_k)
            data["anchor"] = data["tuned"] if self.anchor == "tuned" else data["wcl"]
            if self.mode == "pure":
                data["anchor"] = np.broadcast_to(data["sens"].mean(1)[:, None], data["wcl"].shape).copy()
        self.train_graphs = [graph for data, episodes in train_sets
                             for graph in build_graphs(data, episodes, self.mode, data["anchor"], self.relative_rssi)]
        self.val_graphs = [graph for data, episodes in val_sets
                           for graph in build_graphs(data, episodes, self.mode, data["anchor"], self.relative_rssi)]
        self.test_graphs = [build_graphs(data, range(len(data["sens"])), self.mode, data["anchor"], self.relative_rssi)
                            for data in test_data]
        self.test_city_names = [data["name"] for data in test_data]

    def train_dataloader(self):
        return DataLoader(self.train_graphs, batch_size=self.batch_size, shuffle=True, num_workers=self.workers)

    def val_dataloader(self):
        return DataLoader(self.val_graphs, batch_size=512, num_workers=self.workers)

    def test_dataloader(self):
        return [DataLoader(graphs, batch_size=512, num_workers=self.workers) for graphs in self.test_graphs]