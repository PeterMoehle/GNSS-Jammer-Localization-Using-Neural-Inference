"""Render exported jammer predictions in their Sionna RT scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _resolve_scene_source(scene_name: str, baked_scenes_dir: Path) -> Any:
    from sionna import rt

    candidate = Path(scene_name).expanduser()
    if candidate.is_file():
        return candidate

    scene_dir = baked_scenes_dir / scene_name
    metadata_path = scene_dir / "scene_meta.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        xml_path = scene_dir / metadata["xml_filename"]
        if not xml_path.is_file():
            raise FileNotFoundError(f"Baked scene XML not found: {xml_path}")
        return xml_path

    if hasattr(rt.scene, scene_name):
        return getattr(rt.scene, scene_name)
    raise FileNotFoundError(
        f"Scene '{scene_name}' is neither a baked scene in {baked_scenes_dir} "
        "nor a built-in Sionna RT scene. Pass --scene with an XML path to override."
    )


def _scene_bounds(scene) -> tuple[np.ndarray, np.ndarray]:
    bbox = scene.mi_scene.bbox()
    minimum = np.asarray([bbox.min.x, bbox.min.y, bbox.min.z], dtype=float)
    maximum = np.asarray([bbox.max.x, bbox.max.y, bbox.max.z], dtype=float)
    return minimum, maximum


def _add_prediction_devices(
    scene, prediction: list[float], truth: list[float], display_radius: float
) -> None:
    from sionna.rt import Receiver, Transmitter

    scene.add(Transmitter(
        name="jammer_prediction", position=prediction,
        color=(1.0, 0.12, 0.12), display_radius=display_radius,
    ))
    scene.add(Receiver(
        name="jammer_ground_truth", position=truth,
        color=(0.1, 1.0, 0.8), display_radius=display_radius,
    ))


def _render_heatmap(predictions: dict[str, Any], output_path: Path) -> None:
    heatmap = predictions.get("heatmap")
    if heatmap is None:
        return
    import matplotlib.pyplot as plt

    probability = np.asarray(heatmap["probability"], dtype=float)
    x_m = np.asarray(heatmap["x_m"], dtype=float)
    y_m = np.asarray(heatmap["y_m"], dtype=float)
    if probability.shape != x_m.shape or probability.shape != y_m.shape:
        raise ValueError("Heatmap probability and coordinate grids must have matching shapes")

    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    image = axis.pcolormesh(x_m, y_m, probability, shading="nearest", cmap="magma")
    prediction = predictions["prediction_xyz_m"]
    truth = predictions["ground_truth_xyz_m"]
    axis.scatter(prediction[0], prediction[1], marker="x", s=90, c="#00e5ff", label="Prediction")
    axis.scatter(truth[0], truth[1], marker="+", s=100, c="#7fff00", label="Ground truth")
    axis.set_aspect("equal")
    axis.set_xlabel("Scene-local X (m)")
    axis.set_ylabel("Scene-local Y (m)")
    axis.legend(loc="upper right")
    figure.colorbar(image, ax=axis, label="Posterior probability")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def render_predictions(
    prediction_path: Path,
    output_dir: Path,
    scene_override: str | None = None,
    baked_scenes_dir: Path | None = None,
    resolution: int = 1024,
    samples: int = 32,
) -> list[Path]:
    from sionna.rt import Camera, load_scene

    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    if predictions.get("schema_version") != 1:
        raise ValueError("Unsupported prediction JSON schema version")
    prediction = predictions.get("prediction_xyz_m")
    truth = predictions.get("ground_truth_xyz_m")
    if not prediction or not truth or len(prediction) != 3 or len(truth) != 3:
        raise ValueError("Prediction JSON must contain 3D prediction and ground-truth coordinates")

    scene_name = scene_override or predictions.get("scene_name")
    if not scene_name:
        raise ValueError("Scene name is missing; provide --scene")
    repo_root = Path(__file__).resolve().parents[2]
    baked_scenes_dir = baked_scenes_dir or repo_root / "workspace_inputs" / "baked_scenes"
    scene_source = _resolve_scene_source(scene_name, baked_scenes_dir)
    scene = load_scene(scene_source, merge_shapes=True)
    minimum, maximum = _scene_bounds(scene)
    overlay_xy = np.asarray([prediction[:2], truth[:2]], dtype=float)
    xy_minimum = np.minimum(minimum[:2], overlay_xy.min(axis=0))
    xy_maximum = np.maximum(maximum[:2], overlay_xy.max(axis=0))
    center = np.asarray([
        (xy_minimum[0] + xy_maximum[0]) / 2,
        (xy_minimum[1] + xy_maximum[1]) / 2,
        (minimum[2] + maximum[2]) / 2,
    ])
    span = float(np.max(xy_maximum - xy_minimum))
    if not np.isfinite(span) or span <= 0:
        span = 100.0
    _add_prediction_devices(scene, prediction, truth, max(span * 0.015, 1.5))
    oblique_distance = span * 1.0
    topdown_distance = span * 2.2
    center[2] = max(center[2], float(prediction[2]), float(truth[2]))
    camera_specs = {
        "oblique": (
            [float(center[0] - oblique_distance), float(center[1] - oblique_distance), float(center[2] + oblique_distance * 0.65)],
            center.tolist(),
        ),
        "topdown": (
            [float(center[0]), float(center[1]), float(center[2] + topdown_distance)],
            center.tolist(),
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prediction_path.stem}_{scene_name.replace('/', '_')}"
    outputs = []
    for view, (position, look_at) in camera_specs.items():
        destination = output_dir / f"{stem}_{view}.png"
        camera = Camera(position=position, look_at=look_at)
        scene.render_to_file(
            camera=camera,
            filename=str(destination),
            resolution=(resolution, resolution),
            num_samples=samples,
        )
        outputs.append(destination)

    if predictions.get("heatmap"):
        posterior_path = output_dir / f"{stem}_posterior.png"
        _render_heatmap(predictions, posterior_path)
        outputs.append(posterior_path)
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSON created by prediction_export")
    parser.add_argument("--output-dir", type=Path, default=Path("visualization"))
    parser.add_argument("--scene", help="Override scene name or pass a Sionna XML path")
    parser.add_argument("--baked-scenes-dir", type=Path)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=32)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.resolution < 1 or args.samples < 1:
        raise SystemExit("--resolution and --samples must be positive")
    try:
        outputs = render_predictions(
            args.predictions,
            args.output_dir,
            scene_override=args.scene,
            baked_scenes_dir=args.baked_scenes_dir,
            resolution=args.resolution,
            samples=args.samples,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
    for output in outputs:
        print(f"Rendered {output}")


if __name__ == "__main__":
    main()
