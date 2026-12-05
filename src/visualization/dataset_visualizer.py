"""Browse generated jammer-localization HDF5 datasets in a local Streamlit app.

Run with::

	streamlit run src/visualization/dataset_visualizer.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np


@dataclass(frozen=True)
class DatasetInfo:
	path: Path
	episodes: int
	timesteps: int
	sensors: int
	rssi_key: str
	scene_name: str
	attributes: dict[str, Any]


@dataclass
class Snapshot:
	episode: int
	timestep: int
	time_s: float | None
	sensors: np.ndarray
	jammer: np.ndarray
	rssi_dbm: np.ndarray
	detected: np.ndarray
	map_free: np.ndarray | None
	map_street: np.ndarray | None
	map_height_m: np.ndarray | None
	map_x_m: np.ndarray | None
	map_y_m: np.ndarray | None
	los: np.ndarray | None
	num_paths: np.ndarray | None
	path_gain_db: np.ndarray | None


def _dataset(file: h5py.File, key: str) -> h5py.Dataset:
	value = file.get(key)
	if not isinstance(value, h5py.Dataset):
		raise TypeError(f"'{key}' must be an HDF5 dataset")
	return value


def inspect_dataset(path: str | Path) -> DatasetInfo:
	"""Validate the common generator schema without loading dataset arrays wholesale."""
	file_path = Path(path).expanduser()
	if not file_path.is_file():
		raise FileNotFoundError(f"Dataset file not found: {file_path}")

	try:
		with h5py.File(file_path, "r") as file:
			required = ("sensors/positions", "jammer/positions")
			missing = [key for key in required if key not in file]
			rssi_key = next(
				(key for key in ("measurements/rssi_dbm_clamped", "measurements/rssi_dbm") if key in file),
				None,
			)
			if missing:
				raise ValueError(f"Missing required dataset(s): {', '.join(missing)}")
			if rssi_key is None:
				raise ValueError("Missing required dataset: measurements/rssi_dbm_clamped or measurements/rssi_dbm")

			sensor_shape = _dataset(file, "sensors/positions").shape
			jammer_shape = _dataset(file, "jammer/positions").shape
			rssi_shape = _dataset(file, rssi_key).shape
			if len(sensor_shape) != 3 or sensor_shape[-1] != 3:
				raise ValueError("sensors/positions must have shape (episodes, sensors, 3)")
			if len(jammer_shape) != 3 or jammer_shape[-1] != 3:
				raise ValueError("jammer/positions must have shape (episodes, timesteps, 3)")
			if rssi_shape != (jammer_shape[0], jammer_shape[1], sensor_shape[1]):
				raise ValueError(
					"RSSI dimensions must match jammer episodes/timesteps and sensor count; "
					f"got {rssi_shape}"
				)
			if sensor_shape[0] != jammer_shape[0] or min(*sensor_shape[:2], *jammer_shape[:2]) < 1:
				raise ValueError("Dataset must contain at least one episode, timestep, and sensor")

			attributes = {key: _decode_attribute(value) for key, value in file.attrs.items()}
			scene_name = str(attributes.get("scene_name", file_path.stem))
			return DatasetInfo(
				path=file_path,
				episodes=jammer_shape[0],
				timesteps=jammer_shape[1],
				sensors=sensor_shape[1],
				rssi_key=rssi_key,
				scene_name=scene_name,
				attributes=attributes,
			)
	except OSError as exc:
		raise ValueError(f"Could not read HDF5 dataset '{file_path}': {exc}") from exc


def _decode_attribute(value: Any) -> Any:
	if isinstance(value, bytes):
		return value.decode("utf-8", errors="replace")
	if isinstance(value, np.generic):
		return value.item()
	return value


def cursor_to_point(cursor: int, timesteps: int, episodes: int) -> tuple[int, int]:
	"""Convert an episode-major flat cursor to a clamped (episode, timestep)."""
	if timesteps < 1 or episodes < 1:
		raise ValueError("episodes and timesteps must be positive")
	cursor = min(max(int(cursor), 0), episodes * timesteps - 1)
	return divmod(cursor, timesteps)


def point_to_cursor(episode: int, timestep: int, timesteps: int, episodes: int) -> int:
	"""Convert a clamped (episode, timestep) selection to an episode-major cursor."""
	if timesteps < 1 or episodes < 1:
		raise ValueError("episodes and timesteps must be positive")
	episode = min(max(int(episode), 0), episodes - 1)
	timestep = min(max(int(timestep), 0), timesteps - 1)
	return episode * timesteps + timestep


def load_snapshot(info: DatasetInfo, episode: int, timestep: int) -> Snapshot:
	"""Read one point and its episode-specific context from the HDF5 file."""
	episode, timestep = cursor_to_point(
		point_to_cursor(episode, timestep, info.timesteps, info.episodes),
		info.timesteps,
		info.episodes,
	)
	with h5py.File(info.path, "r") as file:
		sensors = np.asarray(_dataset(file, "sensors/positions")[episode], dtype=np.float32)
		jammer = np.asarray(_dataset(file, "jammer/positions")[episode, timestep], dtype=np.float32)
		rssi = np.asarray(_dataset(file, info.rssi_key)[episode, timestep], dtype=np.float32)
		detected = (
			np.asarray(_dataset(file, "measurements/detected_mask")[episode, timestep], dtype=bool)
			if "measurements/detected_mask" in file
			else np.isfinite(rssi)
		)

		def point_measurement(name: str, dtype: Any = np.float32) -> np.ndarray | None:
			key = f"measurements/{name}"
			return np.asarray(_dataset(file, key)[episode, timestep], dtype=dtype) if key in file else None

		def episode_map(name: str, dtype: Any = None) -> np.ndarray | None:
			key = f"map/{name}"
			if key not in file:
				return None
			return np.asarray(_dataset(file, key)[episode], dtype=dtype)

		time_s = None
		if "jammer/time_s" in file:
			times = _dataset(file, "jammer/time_s")
			time_value = times[episode, timestep] if times.ndim == 2 else times[timestep]
			time_s = float(time_value)

		return Snapshot(
			episode=episode,
			timestep=timestep,
			time_s=time_s,
			sensors=sensors,
			jammer=jammer,
			rssi_dbm=rssi,
			detected=detected,
			map_free=episode_map("free", bool),
			map_street=episode_map("street", bool),
			map_height_m=episode_map("surface_height_m", np.float32),
			map_x_m=episode_map("x_m", np.float32),
			map_y_m=episode_map("y_m", np.float32),
			los=point_measurement("los", bool),
			num_paths=point_measurement("num_paths", np.int32),
			path_gain_db=point_measurement("path_gain_db"),
		)


def _build_map_figure(snapshot: Snapshot, show_map: bool, show_trajectory: bool, trajectory: np.ndarray):
	import plotly.graph_objects as go

	figure = go.Figure()
	if show_map and snapshot.map_free is not None:
		grid = snapshot.map_free.astype(np.int8)
		if snapshot.map_street is not None and np.any(snapshot.map_street != snapshot.map_free):
			grid[snapshot.map_street] = 2
		colorscale = [
			[0.0, "#e8e8e2"], [0.32, "#e8e8e2"],
			[0.34, "#bad4c4"], [0.66, "#bad4c4"],
			[0.68, "#d47a45"], [1.0, "#d47a45"],
		]
		figure.add_trace(go.Heatmap(
			z=grid,
			x=snapshot.map_x_m,
			y=snapshot.map_y_m,
			colorscale=colorscale,
			zmin=0,
			zmax=2,
			showscale=False,
			hoverinfo="skip",
			name="Walkable map",
		))

	if show_trajectory and len(trajectory) > 1:
		figure.add_trace(go.Scattergl(
			x=trajectory[:, 0], y=trajectory[:, 1], mode="lines",
			name="Jammer trajectory", line={"color": "#596b76", "width": 2},
		))

	sensor_text = [
		f"Sensor {index:02d}<br>RSSI {snapshot.rssi_dbm[index]:.1f} dBm<br>"
		f"Detected: {'yes' if snapshot.detected[index] else 'no'}<br>"
		f"XYZ: {point[0]:.1f}, {point[1]:.1f}, {point[2]:.1f} m"
		for index, point in enumerate(snapshot.sensors)
	]
	rssi_color = np.where(np.isfinite(snapshot.rssi_dbm), snapshot.rssi_dbm, -120.0)
	figure.add_trace(go.Scattergl(
		x=snapshot.sensors[:, 0], y=snapshot.sensors[:, 1], mode="markers",
		name="Sensors · RSSI", text=sensor_text, hovertemplate="%{text}<extra></extra>",
		marker={
			"size": 11,
			"color": rssi_color,
			"colorscale": "Turbo",
			"cmin": -120,
			"cmax": -30,
			"symbol": np.where(snapshot.detected, "circle", "circle-open"),
			"line": {"color": "#20333b", "width": 1},
			"colorbar": {"title": "RSSI<br>dBm"},
		},
	))
	figure.add_trace(go.Scatter(
		x=[snapshot.jammer[0]], y=[snapshot.jammer[1]], mode="markers",
		name="Jammer", text=[(
			f"Jammer<br>XYZ: {snapshot.jammer[0]:.1f}, {snapshot.jammer[1]:.1f}, "
			f"{snapshot.jammer[2]:.1f} m"
		)], hovertemplate="%{text}<extra></extra>",
		marker={"size": 15, "color": "#d34f3c", "symbol": "diamond", "line": {"color": "white", "width": 2}},
	))
	figure.update_layout(
		template="plotly_white",
		height=610,
		margin={"l": 20, "r": 20, "t": 35, "b": 20},
		legend={"orientation": "h", "y": 1.02, "x": 0},
		xaxis={"title": "X (m)", "scaleanchor": "y", "scaleratio": 1, "gridcolor": "#e4e6e2"},
		yaxis={"title": "Y (m)", "gridcolor": "#e4e6e2"},
	)
	return figure


def _build_rssi_figure(snapshot: Snapshot):
	import plotly.graph_objects as go

	text = []
	for index in range(len(snapshot.sensors)):
		details = [f"Sensor {index:02d}", f"RSSI: {snapshot.rssi_dbm[index]:.1f} dBm",
				   f"Detected: {'yes' if snapshot.detected[index] else 'no'}"]
		if snapshot.los is not None:
			details.append(f"LOS: {'yes' if snapshot.los[index] else 'no'}")
		if snapshot.num_paths is not None:
			details.append(f"Paths: {snapshot.num_paths[index]}")
		text.append("<br>".join(details))

	values = np.where(np.isfinite(snapshot.rssi_dbm), snapshot.rssi_dbm, -120.0)
	figure = go.Figure(go.Bar(
		x=np.arange(len(values)),
		y=values,
		text=["" if detected else "×" for detected in snapshot.detected],
		textposition="outside",
		textfont={"color": "#65747a", "size": 14},
		marker={"color": values, "colorscale": "Turbo", "cmin": -120, "cmax": -30},
		hovertext=text,
		hovertemplate="%{hovertext}<extra></extra>",
	))
	figure.update_layout(
		template="plotly_white",
		height=300,
		margin={"l": 45, "r": 15, "t": 15, "b": 35},
		xaxis={"title": "Sensor index", "dtick": 1},
		yaxis={"title": "RSSI (dBm)", "range": [-125, 5], "gridcolor": "#e4e6e2"},
		showlegend=False,
	)
	return figure


def main() -> None:
	import streamlit as st

	st.set_page_config(page_title="Dataset Explorer", page_icon="📡", layout="wide")
	st.title("GNSS jammer dataset explorer")
	st.caption("Browse generated measurements one episode and timestep at a time.")

	with st.sidebar:
		st.header("Dataset")
		path_text = st.text_input(
			"HDF5 file path",
			value=st.session_state.get("dataset_path", ""),
			placeholder="data/multi_scene_ds/train/munich_train.h5",
		) or ""
		st.session_state["dataset_path"] = path_text

	if not path_text.strip():
		st.info("Enter the path to a generated `.h5` dataset in the sidebar to begin.")
		st.stop()

	try:
		info = inspect_dataset(path_text)
	except (OSError, TypeError, ValueError, KeyError) as exc:
		st.error(str(exc))
		st.stop()

	signature = f"{info.path.resolve()}:{info.episodes}:{info.timesteps}"
	if st.session_state.get("dataset_signature") != signature:
		st.session_state["dataset_signature"] = signature
		st.session_state["point_cursor"] = 0
	cursor = int(st.session_state.get("point_cursor", 0))
	cursor = min(max(cursor, 0), info.episodes * info.timesteps - 1)
	episode, timestep = cursor_to_point(cursor, info.timesteps, info.episodes)

	st.subheader(f"{info.scene_name}  ·  {info.path.name}")
	st.caption(f"{info.episodes:,} episodes · {info.timesteps:,} timesteps each · {info.sensors} sensors")

	nav_left, nav_status, nav_right = st.columns([1, 5, 1])
	if nav_left.button("← Previous", use_container_width=True, disabled=cursor == 0):
		st.session_state["point_cursor"] = cursor - 1
		st.rerun()
	if nav_right.button("Next →", use_container_width=True, disabled=cursor == info.episodes * info.timesteps - 1):
		st.session_state["point_cursor"] = cursor + 1
		st.rerun()
	nav_status.markdown(
		f"<div style='text-align:center;padding:0.35rem'>Point <b>{cursor + 1:,}</b> / "
		f"{info.episodes * info.timesteps:,}</div>",
		unsafe_allow_html=True,
	)

	with st.expander("Jump to a point", expanded=False):
		episode_col, timestep_col = st.columns(2)
		selected_episode = episode_col.number_input(
			"Episode", min_value=0, max_value=info.episodes - 1, value=episode, step=1
		)
		selected_timestep = timestep_col.number_input(
			"Timestep", min_value=0, max_value=info.timesteps - 1, value=timestep, step=1
		)
		if st.button("Go to point", icon=":material/my_location:"):
			st.session_state["point_cursor"] = point_to_cursor(
				selected_episode, selected_timestep, info.timesteps, info.episodes
			)
			st.rerun()

	try:
		snapshot = load_snapshot(info, episode, timestep)
	except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
		st.error(f"Could not load episode {episode}, timestep {timestep}: {exc}")
		st.stop()

	with st.sidebar:
		st.divider()
		st.header("Layers")
		show_map = st.checkbox("Walkable map", value=True, disabled=snapshot.map_free is None)
		show_trajectory = st.checkbox("Episode trajectory", value=True)
		show_truth = st.checkbox("Jammer ground truth", value=True)

	if not show_truth:
		snapshot.jammer = np.full(3, np.nan, dtype=np.float32)

	trajectory = np.empty((0, 3), dtype=np.float32)
	if show_trajectory:
		trajectory_end = timestep + 1 if show_truth else timestep
		with h5py.File(info.path, "r") as file:
			trajectory = np.asarray(
				_dataset(file, "jammer/positions")[episode, :trajectory_end], dtype=np.float32
			)

	metric_cols = st.columns(5)
	metric_cols[0].metric("Episode", f"{episode + 1} / {info.episodes}")
	metric_cols[1].metric("Timestep", f"{timestep + 1} / {info.timesteps}")
	metric_cols[2].metric("Time", f"{snapshot.time_s:.1f} s" if snapshot.time_s is not None else f"{timestep}")
	metric_cols[3].metric("Detected sensors", f"{snapshot.detected.sum()} / {info.sensors}")
	finite_rssi = snapshot.rssi_dbm[np.isfinite(snapshot.rssi_dbm)]
	metric_cols[4].metric("Strongest RSSI", f"{finite_rssi.max():.1f} dBm" if finite_rssi.size else "No signal")

	map_col, signal_col = st.columns([1.45, 1])
	map_col.plotly_chart(
		_build_map_figure(snapshot, show_map, show_trajectory, trajectory),
		use_container_width=True,
		key=f"map-{signature}-{cursor}",
	)
	signal_col.plotly_chart(
		_build_rssi_figure(snapshot),
		use_container_width=True,
		key=f"rssi-{signature}-{cursor}",
	)

	if not show_truth:
		st.caption("Ground truth is hidden. Sensor colors show RSSI; outlined markers indicate no detection.")
	elif np.isfinite(snapshot.jammer).all():
		st.caption(
			f"Jammer XYZ: {snapshot.jammer[0]:.2f}, {snapshot.jammer[1]:.2f}, "
			f"{snapshot.jammer[2]:.2f} m"
		)


if __name__ == "__main__":
	main()