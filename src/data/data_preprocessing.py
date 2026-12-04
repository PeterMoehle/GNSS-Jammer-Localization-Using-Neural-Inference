"""
Contains functions to preprocess the data for training, so main isn't very cluttered
"""
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import ConcatDataset, random_split
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.loader import DataLoader
from torch_geometric.loader.dataloader import DataLoader

from src.prototypes.heatmap.data.dataloader import (
    SionnaMultiSceneDataset,
    SnapshotDataset,
)
from src.prototypes.heatmap.settings import settings


def _load_dataset(filepaths: list[str |Path])-> SionnaMultiSceneDataset:
    """
    Load the dataset from the given filepaths.

    Args:
        filepaths (list): List of file paths to load the dataset from.

    Returns:
        SionnaMultiSceneDataset: The loaded dataset.
    """
    return SionnaMultiSceneDataset(filepaths=filepaths)

def load_dataloader_v1(
    train_dataset_filepaths: list[str | Path],
    test_dataset_filepaths: list[str | Path],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load the Dataloaders for train, val, and test for a "Row Based Dataset".
    The dataset splits each episode of moving jammer into individual rows.
    """

    train_val_dataset: SionnaMultiSceneDataset = _load_dataset(train_dataset_filepaths)
    test_dataset: SionnaMultiSceneDataset = _load_dataset(test_dataset_filepaths)


    # Split before expanding into snapshots
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_val_dataset,
        [int(len(train_val_dataset) * 0.8), len(train_val_dataset) - int(len(train_val_dataset) * 0.8)],
        generator=torch.Generator().manual_seed(42)
    )

    train_snapshot_dataset: SnapshotDataset = SnapshotDataset(train_dataset)
    val_snapshot_dataset: SnapshotDataset = SnapshotDataset(val_dataset)
    test_snapshot_dataset: SnapshotDataset = SnapshotDataset(test_dataset)

    train_dataloader: DataLoader = DataLoader(
        dataset=train_snapshot_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )
    val_dataloader: DataLoader = DataLoader(
        dataset=val_snapshot_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )
    test_dataloader: DataLoader = DataLoader(
        dataset=test_snapshot_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=False,
    )

    return train_dataloader, val_dataloader, test_dataloader

def load_dataloader_v2(
    train_dataset_filepaths: list[str | Path],
    test_dataset_filepaths: list[str | Path],
):
    train_val_dataset: SionnaMultiSceneDataset = _load_dataset(train_dataset_filepaths)
    test_dataset: SionnaMultiSceneDataset = _load_dataset(test_dataset_filepaths)


    # Split before expanding into snapshots
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_val_dataset,
        [int(len(train_val_dataset) * 0.8), len(train_val_dataset) - int(len(train_val_dataset) * 0.8)],
        generator=torch.Generator().manual_seed(42)
    )
    train_dataloader: DataLoader = DataLoader(
        dataset=train_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )
    val_dataloader: DataLoader = DataLoader(
        dataset=val_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
    )
    test_dataloader: DataLoader = DataLoader(
        dataset=test_dataset,
        batch_size=settings.BATCH_SIZE,
        shuffle=False,
    )

    return train_dataloader, val_dataloader, test_dataloader


@dataclass
class AugConfig:
    rssi_noise_std_db: float = 0.0
    power_jitter_db: float = 0.0
    max_sensor_dropout: float = 0.0
    d4: bool = False


CLEAN = AugConfig()


def _measure(gain_db, tx_dbm, sens_dbm, noise_std, rng):
    rssi = tx_dbm + gain_db
    if noise_std > 0:
        rssi = rssi + rng.normal(0.0, noise_std, rssi.shape)
    detected = np.isfinite(rssi) & (rssi >= sens_dbm)
    return np.where(detected, rssi, sens_dbm), detected


class JammerH5Dataset(TorchDataset):
    """Heatmap samples indexed by episode and timestep from a generated HDF5 file."""

    def __init__(self, path, episodes="train", aug=CLEAN, deterministic=False,
                 height_cap_m=50.0, seed=1234, episode_ids=None):
        self.aug, self.deterministic, self.seed, self._rng = aug, deterministic, seed, None
        self.path = Path(path)
        with h5py.File(path, "r") as file:
            attrs = file.attrs
            self.tx_dbm = float(attrs["tx_power_dbm"])
            self.sens_dbm = float(attrs["sensitivity_dbm"])
            self.half_m = float(attrs["roi_half_size_m"])
            resolution_m = float(attrs["grid_resolution_m"])
            n_episodes = file["jammer/positions"].shape[0]

            if episode_ids is not None:
                selected = np.asarray(episode_ids, dtype=np.int64)
            elif episodes == "all":
                selected = np.arange(n_episodes)
            elif episodes in ("train", "test"):
                selected = np.sort(file[f"split/{episodes}_episodes"][:])
            else:
                raise ValueError("episodes must be 'train', 'test', or 'all'")
            if (selected.ndim != 1 or np.any(selected < 0)
                    or np.any(selected >= n_episodes)):
                raise ValueError("episode_ids contain invalid episode indices")
            self.sel = selected.copy()

            sensors = file["sensors/positions"][:][selected]
            jammer = file["jammer/positions"][:][selected]
            self.gain_db = file["measurements/path_gain_db"][:][selected].astype(np.float32)
            self.rssi_stored = file["measurements/rssi_dbm_clamped"][:][selected].astype(np.float32)
            self.detected_stored = file["measurements/detected_mask"][:][selected].astype(bool)
            x_m = file["map/x_m"][:][selected]
            y_m = file["map/y_m"][:][selected]
            free = file["map/free"][:][selected]
            heights = file["map/surface_height_m"][:][selected]

        self.E, self.T, self.N = self.gain_db.shape
        self.center = np.stack([x_m.mean(1), y_m.mean(1)], axis=1)
        self.sens_xy = ((sensors[:, :, :2] - self.center[:, None]) / self.half_m).astype(np.float32)
        self.jam_xy = ((jammer[:, :, :2] - self.center[:, None]) / self.half_m).astype(np.float32)
        self.cell_norm = resolution_m / self.half_m
        self.grid_hw = free.shape[1:]

        ground = np.array([
            np.median(height[mask]) if mask.any() else 0.0
            for height, mask in zip(heights, free)
        ])
        relative_height = np.nan_to_num(
            heights - ground[:, None, None], nan=0.0
        ).clip(0, height_cap_m) / height_cap_m
        self.map_free = free.astype(np.uint8)
        self.map_h = relative_height.astype(np.float16)
        self.map_valid = np.isfinite(heights).astype(np.uint8)

    def __len__(self):
        return self.E * self.T

    def _get_rng(self, index):
        if self.deterministic:
            return np.random.default_rng(self.seed + index)
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker_id = info.id if info else 0
            self._rng = np.random.default_rng(
                (torch.initial_seed() + worker_id) % 2**32
            )
        return self._rng

    def __getitem__(self, index):
        episode, timestep = divmod(index, self.T)
        rng, aug = self._get_rng(index), self.aug
        sensor_xy = self.sens_xy[episode].copy()
        jammer_xy = self.jam_xy[episode, timestep].copy()
        map_tensor = torch.from_numpy(np.stack([
            self.map_free[episode].astype(np.float32),
            self.map_h[episode].astype(np.float32),
            self.map_valid[episode].astype(np.float32),
        ]))

        if aug.d4:
            if rng.random() < 0.5:
                map_tensor = map_tensor.flip(-1)
                sensor_xy[:, 0] *= -1
                jammer_xy[0] *= -1
            if rng.random() < 0.5:
                map_tensor = map_tensor.flip(-2)
                sensor_xy[:, 1] *= -1
                jammer_xy[1] *= -1
            if rng.random() < 0.5 and map_tensor.shape[-1] == map_tensor.shape[-2]:
                map_tensor = map_tensor.transpose(-1, -2).contiguous()
                sensor_xy = np.ascontiguousarray(sensor_xy[:, ::-1])
                jammer_xy = np.ascontiguousarray(jammer_xy[::-1])

        tx_dbm = self.tx_dbm
        if aug.power_jitter_db > 0:
            tx_dbm += rng.uniform(-aug.power_jitter_db, aug.power_jitter_db)
        clean = aug.rssi_noise_std_db == 0 and aug.power_jitter_db == 0
        if clean:
            rssi = self.rssi_stored[episode, timestep].copy()
            detected = self.detected_stored[episode, timestep].copy()
            rssi_prev = self.rssi_stored[episode, max(timestep - 1, 0)].copy()
        else:
            rssi, detected = _measure(
                self.gain_db[episode, timestep], tx_dbm, self.sens_dbm,
                aug.rssi_noise_std_db, rng,
            )
            rssi_prev, _ = _measure(
                self.gain_db[episode, max(timestep - 1, 0)], tx_dbm,
                self.sens_dbm, aug.rssi_noise_std_db, rng,
            )

        valid = np.ones(self.N, dtype=bool)
        if aug.max_sensor_dropout > 0:
            valid = rng.random(self.N) >= rng.uniform(0, aug.max_sensor_dropout)
            if valid.sum() < 3:
                valid[rng.choice(self.N, 3, replace=False)] = True
        detected = detected & valid

        power = np.where(detected, 10.0 ** (rssi.astype(np.float64) / 10.0), 0.0)
        if power.sum() > 0:
            wcl = (power[:, None] * sensor_xy).sum(0) / power.sum()
        else:
            wcl = sensor_xy[valid].mean(0)
        wcl_offset = wcl[None] - sensor_xy
        strongest = rssi[detected].max() if detected.any() else self.sens_dbm
        sensor_features = np.concatenate([
            sensor_xy,
            ((rssi - self.sens_dbm) / 60.0)[:, None],
            np.clip((rssi - strongest) / 30.0, -3, 0)[:, None],
            detected[:, None].astype(np.float32),
            wcl_offset,
            np.linalg.norm(wcl_offset, axis=1, keepdims=True),
            ((rssi - rssi_prev) / 20.0)[:, None],
        ], axis=1) * valid[:, None]

        return {
            "sensor_feats": torch.from_numpy(sensor_features.astype(np.float32)),
            "sensor_valid": torch.from_numpy(valid),
            "map": map_tensor,
            "target_xy": torch.from_numpy(jammer_xy.astype(np.float32)),
            "wcl_xy": torch.from_numpy(wcl.astype(np.float32)),
            "half_m": torch.tensor(self.half_m, dtype=torch.float32),
        }


def replicate_episode_split(filepaths, train_fraction=0.8, seed=42):
    """Split declared training episodes into train and validation subsets."""
    index_map = []
    for file_index, path in enumerate(filepaths):
        with h5py.File(path, "r") as file:
            if "split/train_episodes" in file:
                selected_episodes = np.asarray(file["split/train_episodes"][:], dtype=np.int64)
            else:
                selected_episodes = np.arange(file["sensors/positions"].shape[0])
            index_map.extend(
                (file_index, episode)
                for episode in selected_episodes
            )
    train_count = int(len(index_map) * train_fraction)
    train_subset, val_subset = random_split(
        list(range(len(index_map))),
        [train_count, len(index_map) - train_count],
        generator=torch.Generator().manual_seed(seed),
    )

    def by_file(subset):
        selected = {i: [] for i in range(len(filepaths))}
        for global_index in subset.indices:
            file_index, episode = index_map[global_index]
            selected[file_index].append(episode)
        return selected

    return by_file(train_subset), by_file(val_subset)


def _concat_heatmap_datasets(filepaths, episode_ids, aug, deterministic):
    parts = [
        JammerH5Dataset(
            filepaths[file_index], episode_ids=ids, aug=aug,
            deterministic=deterministic,
        )
        for file_index, ids in episode_ids.items() if ids
    ]
    return ConcatDataset(parts)


def _check_heatmap_dataset(ds, checks=20):
    rng = np.random.default_rng(0)
    with h5py.File(ds.path, "r") as file:
        for index in rng.choice(len(ds), min(checks, len(ds)), replace=False):
            episode, timestep = divmod(int(index), ds.T)
            file_episode = int(ds.sel[episode])
            world_position = ds.jam_xy[episode, timestep] * ds.half_m + ds.center[episode]
            reference_position = file["jammer/positions"][file_episode, timestep, :2]
            reference_rssi = file["measurements/rssi_dbm_clamped"][file_episode, timestep]
            assert np.abs(world_position - reference_position).max() < 1e-2
            assert np.abs(ds.rssi_stored[episode, timestep] - reference_rssi).max() < 1e-3


def load_heatmap_dataloaders(
    train_files,
    test_files,
    batch_size=None,
    eval_batch_size=None,
    workers=4,
    check=True,
    ood_test_files=None,
) -> tuple[TorchDataLoader, TorchDataLoader, TorchDataLoader, TorchDataLoader | None, JammerH5Dataset]:
    """Load HEATMAP train/validation plus separate ID and optional OOD tests."""
    train_files = [Path(path) for path in train_files]
    test_files = [Path(path) for path in test_files]
    ood_test_files = [Path(path) for path in (ood_test_files or [])]
    train_ids, val_ids = replicate_episode_split(train_files)
    train_ds = _concat_heatmap_datasets(train_files, train_ids, CLEAN, False)
    val_ds = _concat_heatmap_datasets(train_files, val_ids, CLEAN, True)
    id_test_parts = [
        JammerH5Dataset(path, episodes="test", aug=CLEAN, deterministic=True)
        for path in test_files
    ]
    id_test_ds = ConcatDataset(id_test_parts)
    ood_test_parts = [
        JammerH5Dataset(path, episodes="all", aug=CLEAN, deterministic=True)
        for path in ood_test_files
    ]
    ood_test_ds = ConcatDataset(ood_test_parts) if ood_test_parts else None

    all_parts = [*train_ds.datasets, *val_ds.datasets, *id_test_parts, *ood_test_parts]
    reference = all_parts[0]
    for dataset in all_parts[1:]:
        if (dataset.N != reference.N or dataset.grid_hw != reference.grid_hw
                or not np.isclose(dataset.half_m, reference.half_m)
                or not np.isclose(dataset.cell_norm, reference.cell_norm)):
            raise ValueError("Heatmap datasets must share sensor count and map geometry")

    print(
        f"episodes train {sum(map(len, train_ids.values()))} | "
        f"val {sum(map(len, val_ids.values()))} | "
        f"test_id {sum(dataset.E for dataset in id_test_parts)} | "
        f"test_ood {sum(dataset.E for dataset in ood_test_parts)}"
    )
    print(
        f"snapshots train {len(train_ds)} | val {len(val_ds)} | "
        f"test_id {len(id_test_ds)} | test_ood {len(ood_test_ds) if ood_test_ds else 0}"
    )
    if check:
        for dataset in [*val_ds.datasets, *id_test_parts, *ood_test_parts]:
            _check_heatmap_dataset(dataset)

    batch_size = settings.HEATMAP_BATCH_SIZE if batch_size is None else batch_size
    eval_batch_size = settings.HEATMAP_BATCH_SIZE if eval_batch_size is None else eval_batch_size
    pin_memory = torch.cuda.is_available()
    loader_options = {
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": workers > 0,
    }
    return (
        TorchDataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_options),
        TorchDataLoader(val_ds, batch_size=eval_batch_size, **loader_options),
        TorchDataLoader(id_test_ds, batch_size=eval_batch_size, **loader_options),
        TorchDataLoader(ood_test_ds, batch_size=eval_batch_size, **loader_options)
        if ood_test_ds is not None else None,
        reference,
    )

