"""Run one model on an HDF5 episode and export scene-local predictions as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch

from src.prototypes.heatmap.data.dataloader import (
    SionnaMultiSceneDataset,
    make_snapshot,
)
from src.data.data_preprocessing import CLEAN, JammerH5Dataset
from src.prototypes.heatmap.model import (
    GNN,
    FlowGNN,
    JammerHeatmapNet,
    TimestepGNN,
    decode_heatmap,
)
from src.prototypes.heatmap.settings import settings


def _checkpoint_state(path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"], checkpoint
    if isinstance(checkpoint, dict) and checkpoint and all(
        isinstance(value, torch.Tensor) for value in checkpoint.values()
    ):
        return checkpoint, {}
    raise ValueError(f"Unsupported checkpoint format: {path}")


def _numpy(value: torch.Tensor) -> list:
    return value.detach().cpu().float().numpy().tolist()


def heatmap_world_xy(normalized_xy, center_xy, half_m: float) -> np.ndarray:
    return np.asarray(normalized_xy, dtype=np.float64) * half_m + np.asarray(
        center_xy, dtype=np.float64
    )


def _build_graph_model(family: str, args: argparse.Namespace) -> torch.nn.Module:
    in_channels = args.in_channels
    if in_channels is None:
        in_channels = 7 if family == "GNN" else 5
    if family == "GNN":
        return GNN(
            in_channels=in_channels,
            out_features=args.out_features,
            dropout_rate=args.dropout,
            num_heads=args.num_heads,
            model_type=args.model_type,
            hidden_channels=args.hidden_channels,
            out_channels=args.out_channels,
            num_layers=args.num_layers,
        )
    if family == "TIMESTEP_GNN":
        return TimestepGNN(
            in_channels=in_channels,
            hidden_channels=args.hidden_channels,
            num_heads=args.num_heads,
            num_gnn_layers=args.num_layers,
            dropout_rate=args.dropout,
            out_features=args.out_features,
        )
    return FlowGNN(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout_rate=args.dropout,
        coord_dim=args.out_features,
    )


def _graph_episode(path: Path, episode: int, timestep: int, family: str):
    dataset = SionnaMultiSceneDataset([path])
    if episode < 0 or episode >= len(dataset):
        raise IndexError(f"Episode {episode} is outside 0..{len(dataset) - 1}")
    data = dataset[episode]
    if timestep < 0 or timestep >= data.y_pos.shape[0]:
        raise IndexError(f"Timestep {timestep} is outside 0..{data.y_pos.shape[0] - 1}")
    if family in {"GNN", "FLOW_GNN"}:
        data = make_snapshot(data, timestep)
    return data


def _sample_metadata(path: Path, episode: int, timestep: int) -> dict[str, Any]:
    with h5py.File(path, "r") as file:
        if episode < 0 or episode >= file["jammer/positions"].shape[0]:
            raise IndexError(f"Episode {episode} is outside the HDF5 file")
        if timestep < 0 or timestep >= file["jammer/positions"].shape[1]:
            raise IndexError(f"Timestep {timestep} is outside the HDF5 file")
        positions = file["jammer/positions"][episode]
        sensors = file["sensors/positions"][episode]
        scene_name = file.attrs.get("scene_name", "unknown")
        if isinstance(scene_name, bytes):
            scene_name = scene_name.decode("utf-8")
        result = {
            "scene_name": str(scene_name),
            "episode": int(episode),
            "timestep": int(timestep),
            "ground_truth_trajectory_xyz_m": positions.tolist(),
            "sensor_positions_xyz_m": sensors.tolist(),
        }
        if "measurements/rssi_dbm_clamped" in file:
            result["sensor_rssi_dbm"] = file[
                "measurements/rssi_dbm_clamped"
            ][episode, timestep].astype(float).tolist()
        if "measurements/detected_mask" in file:
            result["sensor_detected"] = file[
                "measurements/detected_mask"
            ][episode, timestep].astype(bool).tolist()
        if "time/timestamps_s" in file:
            result["timestamps_s"] = file["time/timestamps_s"][episode].tolist()
        return result


def predict(args: argparse.Namespace) -> dict[str, Any]:
    path, checkpoint_path = Path(args.dataset), Path(args.checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    state, checkpoint = _checkpoint_state(checkpoint_path, device)
    family = args.family
    metadata = _sample_metadata(path, args.episode, args.timestep)
    metadata["schema_version"] = 1
    metadata["model"] = {"family": family, "checkpoint": str(checkpoint_path.resolve())}
    metadata["coordinate_frame"] = "Sionna scene-local XYZ, meters"

    if family == "HEATMAP":
        dataset = JammerH5Dataset(
            path, episodes="all", aug=CLEAN, deterministic=True,
            episode_ids=[args.episode],
        )
        if args.timestep < 0 or args.timestep >= dataset.T:
            raise IndexError(f"Timestep {args.timestep} is outside 0..{dataset.T - 1}")
        grid_hw = tuple(checkpoint.get("grid_hw", dataset.grid_hw))
        cell_norm = float(checkpoint.get("cell_norm", dataset.cell_norm))
        if grid_hw != dataset.grid_hw or not np.isclose(cell_norm, dataset.cell_norm):
            raise ValueError(
                "Checkpoint heatmap geometry does not match the dataset "
                f"(checkpoint={grid_hw}/{cell_norm}, dataset={dataset.grid_hw}/{dataset.cell_norm})"
            )
        model = JammerHeatmapNet(grid_hw=grid_hw, cell_norm=cell_norm)
        model.load_state_dict(state)
        model.to(device).eval()
        sample = dataset[args.timestep]
        batch = {key: value.unsqueeze(0).to(device) for key, value in sample.items()}
        with torch.inference_mode():
            output = model(batch["sensor_feats"], batch["sensor_valid"], batch["map"])
            decoded = decode_heatmap(output, model)
        center = dataset.center[0]
        scale = dataset.half_m
        position_xy = heatmap_world_xy(decoded["pos"][0].cpu().numpy(), center, scale)
        metadata["prediction_xyz_m"] = [
            float(position_xy[0]), float(position_xy[1]),
            float(metadata["ground_truth_trajectory_xyz_m"][args.timestep][2]),
        ]
        metadata["prediction_z_source"] = "ground-truth jammer height; display only"
        metadata["prediction_confidence"] = float(decoded["conf"][0].cpu())
        metadata["heatmap"] = {
            "probability": _numpy(decoded["prob"][0]).reshape(model.Hl, model.Wl),
            "x_m": (center[0] + model.cell_xy[:, 0].cpu().numpy().reshape(model.Hl, model.Wl) * scale).tolist(),
            "y_m": (center[1] + model.cell_xy[:, 1].cpu().numpy().reshape(model.Hl, model.Wl) * scale).tolist(),
            "roi_center_xy_m": center.tolist(),
            "roi_half_size_m": float(scale),
        }
    else:
        model = _build_graph_model(family, args)
        model.load_state_dict(state)
        model.to(device).eval()
        episode_data = _graph_episode(path, args.episode, args.timestep, family)
        batch = Batch.from_data_list([episode_data]).to(device)
        with torch.inference_mode():
            if family == "GNN":
                raw, prediction, weight = model(batch)
                metadata["prediction_xyz_m"] = _numpy(prediction[0])
                metadata["model"]["raw_prediction_xyz_m"] = _numpy(raw[0])
                metadata["model"]["fusion_weight"] = _numpy(weight[0])
            elif family == "TIMESTEP_GNN":
                prediction, _ = model(batch)
                metadata["prediction_trajectory_xyz_m"] = _numpy(prediction[0])
                metadata["prediction_xyz_m"] = _numpy(prediction[0, args.timestep])
            else:
                generator = torch.Generator(device=device).manual_seed(args.seed)
                position = torch.randn((1, model.coord_dim), generator=generator, device=device)
                dt = 1.0 / args.integration_steps
                for step in range(args.integration_steps):
                    time = torch.full((1,), step * dt, device=device, dtype=position.dtype)
                    position = position + dt * model(batch, position, time)
                metadata["prediction_xyz_m"] = _numpy(model.denormalize_pos(position)[0])

    truth_trajectory = metadata["ground_truth_trajectory_xyz_m"]
    metadata["ground_truth_xyz_m"] = truth_trajectory[args.timestep]
    if metadata.get("prediction_trajectory_xyz_m") is not None:
        metadata["ground_truth_trajectory_xyz_m"] = truth_trajectory
    else:
        metadata.pop("ground_truth_trajectory_xyz_m")
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=["GNN", "TIMESTEP_GNN", "FLOW_GNN", "HEATMAP"])
    parser.add_argument("--dataset", required=True, help="Input HDF5 dataset")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="Output prediction JSON")
    parser.add_argument("--episode", type=int, default=0, help="Episode index in the HDF5 file")
    parser.add_argument("--timestep", type=int, default=0, help="Timestep within the episode")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--integration-steps", type=int, default=32)
    parser.add_argument("--in-channels", type=int, default=None)
    parser.add_argument("--out-features", type=int, default=settings.OUT_FEATURES)
    parser.add_argument("--hidden-channels", type=int, default=settings.HIDDEN_CHANNELS)
    parser.add_argument("--out-channels", type=int, default=settings.OUT_CHANNELS)
    parser.add_argument("--num-heads", type=int, default=settings.NUM_HEADS)
    parser.add_argument("--num-layers", type=int, default=settings.NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=settings.DROPOUT_RATE)
    parser.add_argument("--model-type", default=settings.MODEL_TYPE)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.integration_steps < 1:
        raise SystemExit("--integration-steps must be positive")
    try:
        output = predict(args)
    except (ValueError, IndexError, FileNotFoundError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote predictions to {output_path}")


if __name__ == "__main__":
    main()
