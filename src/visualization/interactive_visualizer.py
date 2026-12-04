"""Create a crisp, interactive HTML view of a jammer prediction and its sensors."""

from __future__ import annotations

import argparse
import base64
import json
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np


def build_figure(predictions: dict[str, Any]):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    sensors = np.asarray(predictions["sensor_positions_xyz_m"], dtype=float)
    prediction = np.asarray(predictions["prediction_xyz_m"], dtype=float)
    truth = np.asarray(predictions["ground_truth_xyz_m"], dtype=float)
    rssi = np.asarray(predictions["sensor_rssi_dbm"], dtype=float)
    detected = np.asarray(
        predictions.get("sensor_detected", np.ones(len(sensors), dtype=bool)),
        dtype=bool,
    )
    if sensors.ndim != 2 or sensors.shape[1] != 3:
        raise ValueError("sensor_positions_xyz_m must have shape (sensor_count, 3)")
    if prediction.shape != (3,) or truth.shape != (3,):
        raise ValueError("prediction_xyz_m and ground_truth_xyz_m must each contain XYZ")
    if rssi.shape != (len(sensors),) or detected.shape != (len(sensors),):
        raise ValueError("RSSI and detection arrays must contain one value per sensor")

    scene_name = predictions.get("scene_name", "unknown scene")
    episode = predictions.get("episode", "?")
    timestep = predictions.get("timestep", "?")
    error_m = float(np.linalg.norm(prediction - truth))
    finite_rssi = rssi[np.isfinite(rssi)]
    cmin = float(finite_rssi.min()) if finite_rssi.size else -120.0
    cmax = float(finite_rssi.max()) if finite_rssi.size else 0.0
    if cmin == cmax:
        cmax = cmin + 1.0

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "scene", "rowspan": 2}, {"type": "xy"}], [None, {"type": "xy"}]],
        column_widths=[0.62, 0.38],
        row_heights=[0.56, 0.44],
        horizontal_spacing=0.07,
        vertical_spacing=0.12,
        subplot_titles=("Scene coordinates", "Top-down position", "Sensor signal strength"),
    )

    hover = [
        f"Sensor {index:02d}<br>RSSI: {value:.1f} dBm<br>"
        f"Detected: {'yes' if detected[index] else 'no'}<br>"
        f"X/Y/Z: {point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f} m"
        for index, (point, value) in enumerate(zip(sensors, rssi))
    ]
    figure.add_trace(
        go.Scatter3d(
            x=sensors[:, 0], y=sensors[:, 1], z=sensors[:, 2],
            mode="markers",
            name="Sensors · RSSI",
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            marker={
                "size": 8,
                "color": rssi,
                "colorscale": "Turbo",
                "cmin": cmin,
                "cmax": cmax,
                "showscale": False,
                "line": {"color": "#596a72", "width": 1},
                "opacity": 0.95,
            },
        ),
        row=1, col=1,
    )
    for position, name, color, symbol in (
        (truth, "Real jammer", "#0b8f74", "diamond"),
        (prediction, "Predicted jammer", "#e34b32", "x"),
    ):
        description = (
            f"{name}<br>X/Y/Z: {position[0]:.2f}, {position[1]:.2f}, "
            f"{position[2]:.2f} m"
        )
        figure.add_trace(
            go.Scatter3d(
                x=[position[0]], y=[position[1]], z=[position[2]],
                mode="markers",
                name=name,
                text=[description],
                hovertemplate="%{text}<extra></extra>",
                marker={"size": 11, "color": color, "symbol": symbol,
                        "line": {"color": "#ffffff", "width": 2}},
            ),
            row=1, col=1,
        )

    figure.add_trace(
        go.Scatter3d(
            x=[truth[0], prediction[0]],
            y=[truth[1], prediction[1]],
            z=[truth[2], prediction[2]],
            mode="lines",
            name=f"Position error · {error_m:.1f} m",
            line={"color": "#354052", "width": 3, "dash": "dash"},
            hoverinfo="skip",
        ),
        row=1, col=1,
    )

    figure.add_trace(
        go.Scatter(
            x=sensors[:, 0], y=sensors[:, 1],
            mode="markers",
            name="Sensors",
            text=hover,
            hovertemplate="%{text}<extra></extra>",
            marker={"size": 9, "color": rssi, "colorscale": "Turbo",
                    "cmin": cmin, "cmax": cmax, "showscale": False,
                    "symbol": np.where(detected, "circle", "circle-open"),
                    "line": {"color": "#ffffff", "width": 1}},
            showlegend=False,
        ),
        row=1, col=2,
    )
    for position, name, color, symbol in (
        (truth, "Real jammer", "#0b8f74", "diamond"),
        (prediction, "Predicted jammer", "#e34b32", "x"),
    ):
        figure.add_trace(
            go.Scatter(
                x=[position[0]], y=[position[1]],
                mode="markers", name=name,
                text=[f"{name}<br>X: {position[0]:.1f} m<br>Y: {position[1]:.1f} m"],
                hovertemplate="%{text}<extra></extra>",
                marker={"size": 15, "color": color, "symbol": symbol,
                        "line": {"color": "#ffffff", "width": 1}},
            ),
            row=1, col=2,
        )
    sensor_ids = np.arange(len(sensors))
    figure.add_trace(
        go.Bar(
            x=sensor_ids,
            y=rssi - cmin,
            name="RSSI",
            marker={"color": rssi, "colorscale": "Turbo", "cmin": cmin,
                    "cmax": cmax, "line": {"width": 0}},
            customdata=np.column_stack([
                detected, sensors[:, 0], sensors[:, 1], rssi,
            ]),
            hovertemplate=(
                "Sensor %{x:02d}<br>RSSI: %{customdata[3]:.1f} dBm<br>"
                "Detected: %{customdata[0]}<br>"
                "X/Y: %{customdata[1]:.1f}, %{customdata[2]:.1f} m"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=2, col=2,
    )

    figure.update_layout(
        title={
            "text": (
                f"Jammer localization <sup>{scene_name} · episode {episode} · "
                f"timestep {timestep} · position error {error_m:.1f} m · "
                "◆ real · × predicted · sensor color = RSSI (dBm)</sup>"
            ),
            "x": 0.04,
            "xanchor": "left",
        },
        template="plotly_white",
        height=850,
        margin={"l": 20, "r": 35, "t": 100, "b": 35},
        paper_bgcolor="#f4f7f8",
        plot_bgcolor="#ffffff",
        font={"family": "Aptos, Segoe UI, sans-serif", "color": "#1c2933", "size": 13},
        showlegend=False,
        hoverlabel={"bgcolor": "#102630", "font": {"color": "#ffffff", "size": 13}},
        bargap=0.18,
    )
    figure.update_scenes(
        xaxis_title="Scene-local X (m)",
        yaxis_title="Scene-local Y (m)",
        zaxis_title="Scene-local Z (m)",
        aspectmode="data",
        bgcolor="#f7fafb",
        camera={"eye": {"x": 1.55, "y": 1.45, "z": 1.15}},
        xaxis={"showbackground": True, "backgroundcolor": "#edf2f3", "gridcolor": "#d8e1e4"},
        yaxis={"showbackground": True, "backgroundcolor": "#edf2f3", "gridcolor": "#d8e1e4"},
        zaxis={"showbackground": True, "backgroundcolor": "#edf2f3", "gridcolor": "#d8e1e4"},
    )
    figure.update_xaxes(title_text="Scene-local X (m)", showgrid=True, gridcolor="#e3e9eb", row=1, col=2)
    figure.update_yaxes(title_text="Scene-local Y (m)", showgrid=True, gridcolor="#e3e9eb", scaleanchor="x", scaleratio=1, row=1, col=2)
    figure.update_xaxes(title_text="Sensor index", dtick=1, showgrid=False, row=2, col=2)
    rssi_ticks = np.arange(np.floor(cmin / 10) * 10, cmax + 10, 10)
    figure.update_yaxes(
        title_text="RSSI (dBm)",
        range=[0, cmax - cmin + 3],
        tickvals=rssi_ticks - cmin,
        ticktext=[f"{value:.0f}" for value in rssi_ticks],
        showgrid=True,
        gridcolor="#e3e9eb",
        row=2,
        col=2,
    )
    return figure


def _render_sionna_scene(
    predictions: dict[str, Any],
    scene_override: str | None,
    baked_scenes_dir: Path | None,
    resolution: int,
    samples: int,
) -> tuple[str, str]:
    import mitsuba as mi
    from matplotlib import colormaps
    from sionna.rt import Camera, Receiver, Transmitter, load_scene

    from src.visualization.visualize_predictions import _resolve_scene_source

    scene_name = scene_override or predictions.get("scene_name")
    if not scene_name:
        raise ValueError("Scene name is missing; pass --scene with a scene name or XML path")
    repo_root = Path(__file__).resolve().parents[2]
    baked_scenes_dir = baked_scenes_dir or repo_root / "workspace_inputs" / "baked_scenes"
    scene_source = _resolve_scene_source(scene_name, baked_scenes_dir)
    scene: Any = load_scene(scene_source, merge_shapes=True)

    sensors = np.asarray(predictions["sensor_positions_xyz_m"], dtype=float)
    prediction = np.asarray(predictions["prediction_xyz_m"], dtype=float)
    truth = np.asarray(predictions["ground_truth_xyz_m"], dtype=float)
    positions = np.vstack([sensors, prediction, truth])
    xy_center = (positions[:, :2].min(axis=0) + positions[:, :2].max(axis=0)) / 2
    xy_span = float(np.ptp(positions[:, :2], axis=0).max())
    xy_span = max(xy_span, 60.0)
    bbox = scene.mi_scene.bbox()
    scene_min_z, scene_max_z = float(bbox.min.z), float(bbox.max.z)
    look_z = float(scene_min_z + (scene_max_z - scene_min_z) * 0.12)
    look_at = mi.Point3f(
        float(xy_center[0]),
        float(xy_center[1]),
        look_z,
    )
    camera_distance = xy_span * 1.05
    camera = Camera(
        position=mi.Point3f(
            float(xy_center[0] - camera_distance * 0.8),
            float(xy_center[1] - camera_distance),
            float(look_z + camera_distance * 0.9),
        ),
        look_at=look_at,
    )

    rssi = np.asarray(predictions["sensor_rssi_dbm"], dtype=float)
    finite_rssi = rssi[np.isfinite(rssi)]
    low = float(finite_rssi.min()) if finite_rssi.size else -120.0
    high = float(finite_rssi.max()) if finite_rssi.size else 0.0
    if high <= low:
        high = low + 1.0
    colors = colormaps["turbo"]((rssi - low) / (high - low))
    marker_radius = max(1.5, xy_span * 0.003)
    for index, (position, color) in enumerate(zip(sensors, colors)):
        scene.add(Receiver(
            name=f"sensor_{index:03d}",
            position=mi.Point3f(*(float(value) for value in position)),
            color=(float(color[0]), float(color[1]), float(color[2])),
            display_radius=marker_radius,
        ))
    scene.add(Receiver(
        name="jammer_real",
        position=mi.Point3f(*(float(value) for value in truth)),
        color=(0.05, 0.95, 0.60),
        display_radius=marker_radius * 1.8,
    ))
    scene.add(Transmitter(
        name="jammer_prediction",
        position=mi.Point3f(*(float(value) for value in prediction)),
        color=(1.0, 0.16, 0.12),
        display_radius=marker_radius * 1.8,
    ))

    with tempfile.TemporaryDirectory(prefix="gnss-sionna-") as temporary_directory:
        image_path = Path(temporary_directory) / "sionna-scene.png"
        scene.render_to_file(
            camera=camera,
            filename=str(image_path),
            resolution=(resolution, round(resolution * 9 / 16)),
            num_samples=samples,
            fov=55,
        )
        image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return image_data, str(scene_name)


def export_interactive_html(
    prediction_path: Path,
    output_path: Path,
    scene_override: str | None = None,
    baked_scenes_dir: Path | None = None,
    scene_resolution: int = 1920,
    scene_samples: int = 32,
) -> Path:
    import plotly.io as pio

    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    missing = [
        key for key in ("sensor_positions_xyz_m", "prediction_xyz_m", "ground_truth_xyz_m", "sensor_rssi_dbm")
        if key not in predictions
    ]
    if missing:
        raise ValueError(
            f"Prediction JSON is missing {', '.join(missing)}; rerun prediction_export with the latest version."
        )
    figure = build_figure(predictions)
    scene_image, scene_name = _render_sionna_scene(
        predictions,
        scene_override,
        baked_scenes_dir,
        scene_resolution,
        scene_samples,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plot_html = pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=True,
        config={"responsive": True, "displaylogo": False, "scrollZoom": True},
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jammer localization · {scene_name}</title>
<style>
:root {{ color-scheme: light; font-family: Aptos, "Segoe UI", sans-serif; color: #1c2933; background: #edf2f3; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; }}
header {{ padding: 22px clamp(18px, 4vw, 56px) 12px; }}
h1 {{ margin: 0; font-size: 24px; font-weight: 650; }}
.subtitle {{ margin-top: 5px; color: #5b6d74; font-size: 14px; }}
main {{ padding: 0 clamp(12px, 3vw, 40px) 36px; }}
.scene-panel {{ overflow: hidden; border: 1px solid #cbd6d9; border-radius: 6px; background: #132126; }}
.scene-heading {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 12px 16px; background: #fff; }}
.scene-heading strong {{ font-size: 15px; }}
.key {{ color: #43565d; font-size: 13px; }}
.key b {{ margin-left: 12px; font-weight: 600; }}
.key .sensors {{ color: #188fa2; }} .key .real {{ color: #07875d; }} .key .pred {{ color: #d83a30; }}
.scene-image {{ display: block; width: 100%; height: min(68vh, 900px); min-height: 360px; object-fit: contain; background: #10191d; }}
.scene-caption {{ padding: 8px 14px; color: #c4d2d6; font-size: 12px; background: #18272c; }}
.charts {{ margin-top: 16px; overflow: hidden; border: 1px solid #d5dfe1; border-radius: 6px; background: #f4f7f8; }}
@media (max-width: 700px) {{ .scene-image {{ height: 54vh; min-height: 280px; }} .scene-heading {{ align-items: flex-start; flex-direction: column; }} }}
</style>
</head>
<body>
<header><h1>Jammer localization</h1><div class="subtitle">Sionna RT · {scene_name} · episode {predictions.get("episode", "?")} · timestep {predictions.get("timestep", "?")}</div></header>
<main>
<section class="scene-panel" aria-label="Sionna RT scene">
  <div class="scene-heading"><strong>Buildings and radio devices in the Sionna scene</strong><span class="key"><b class="sensors">● sensors · RSSI</b><b class="real">◆ real jammer</b><b class="pred">● predicted jammer</b></span></div>
  <img class="scene-image" src="data:image/png;base64,{scene_image}" alt="Sionna RT rendered scene with buildings, sensors colored by RSSI, and real and predicted jammer positions">
  <div class="scene-caption">High-resolution Sionna RT render focused on the episode sensor field. RSSI uses the same Turbo color scale as the interactive plots below.</div>
</section>
<section class="charts" aria-label="Interactive sensor and prediction charts">{plot_html}</section>
</main>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSON created by prediction_export")
    parser.add_argument("--output", type=Path, help="Output HTML path; defaults beside the JSON")
    parser.add_argument("--scene", help="Override scene name or pass a Sionna XML path")
    parser.add_argument("--baked-scenes-dir", type=Path)
    parser.add_argument("--scene-resolution", type=int, default=1920)
    parser.add_argument("--scene-samples", type=int, default=64)
    parser.add_argument("--open", action="store_true", help="Open the generated visualizer in a browser")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_path = args.output or args.predictions.with_suffix(".interactive.html")
    if args.scene_resolution < 1 or args.scene_samples < 1:
        raise SystemExit("--scene-resolution and --scene-samples must be positive")
    try:
        result = export_interactive_html(
            args.predictions,
            output_path,
            scene_override=args.scene,
            baked_scenes_dir=args.baked_scenes_dir,
            scene_resolution=args.scene_resolution,
            scene_samples=args.scene_samples,
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    print(f"Wrote interactive visualizer to {result}")
    if args.open:
        webbrowser.open(result.resolve().as_uri())


if __name__ == "__main__":
    main()
