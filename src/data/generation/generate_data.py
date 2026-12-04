"""Episode-specific sensor layouts and Sionna RT measurements for the built-in Sionna scenes.

This is the built-in-scene counterpart of the baked-OSM generator. The pipeline, the HDF5
layout and the multi-scene driver are identical; only the walkable-area source differs:
built-in Sionna scenes carry no OSM tags, so "walkable" is derived geometrically
(largest-footprint terrain shape + height tolerance) instead of from road/park/building tags.

python -m src.data.generation.generate_data \
    --config data/config.json \
    --scene-name munich \
    --roi-mode random \
    --episodes 500 \
    --output-name munich_train.h5
"""

import argparse
import gc
import json
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from time import perf_counter
from typing import Literal, get_args

import drjit as dr
import h5py
import mitsuba as mi
import numpy as np
from scipy.ndimage import binary_closing, binary_erosion, label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from sionna import rt
from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene
from tqdm import tqdm

PlacementType = Literal["random", "spread", "lhs"]
SceneName = Literal["munich", "etoile", "florence", "san_francisco"]


@dataclass(frozen=True)
class DataConfig:
    scene_name: SceneName = "etoile"
    walkable_cache_dir: Path = Path("data/cache/walkable_maps")
    frequency_hz: float = 1.57542e9
    tx_power_min_dbm: float = 10.0
    tx_power_max_dbm: float = 30.0
    sensitivity_dbm: float = -110.0
    rssi_noise_std_db: float = 0.0
    max_depth: int = 3
    diffraction: bool = True
    samples_per_src: int = 20_000
    max_num_paths_per_src: int = 250_000
    batch_size: int = 8  # Kept for CLI/JSON config backwards compatibility (unused)
    # Receivers per PathSolver call. Lower = less GPU memory, more calls (slower).
    # Set >= the number of RX points (60 by default) for a single call per episode.
    rx_chunk_size: int = 15
    roi_center_xy_m: tuple[float, float] = (0.0, 0.0)
    roi_half_size_m: float = 500.0
    grid_resolution_m: float = 2.0
    ground_tolerance_m: float = 0.5
    erosion_iterations: int = 0
    # Kept for config compatibility with the OSM generator. Built-in Sionna scenes have no
    # park/street tags, so these two flags have no effect here.
    include_parks_as_walkable: bool = True
    prefer_streets_for_jammer: bool = True
    use_precomputed_walkable_map: bool = True
    cache_walkable_map_if_missing: bool = True
    n_sensors: int = 20
    sensor_height_m: float = 1.5
    jammer_height_m: float = 1.5
    sensor_placements: tuple[PlacementType, ...] = ("spread", "random", "lhs")
    graph_neighbors: int = 3
    episodes: int = 32
    n_steps: int = 60
    dt_s: float = 1.0
    speed_mps: float = 5.0
    heading_std_rad: float = 0.25
    seed: int = 42
    test_fraction: float = 0.2
    output_dir: Path = Path("data/generated")
    output_name: str = ""  # Empty: <scene>_seed<seed>.h5
    overwrite: bool = False
    debug: bool = False
    chunk_episodes: int = 64
    roi_mode: Literal["manual", "auto", "random"] = "random"


@dataclass
class WalkableMap:
    x_m: np.ndarray
    y_m: np.ndarray
    height_m: np.ndarray
    free: np.ndarray
    street: np.ndarray
    sensor_area: np.ndarray
    resolution_m: float

    def lookup(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.atleast_2d(xy)
        ix = np.floor((xy[:, 0] - self.x_m[0]) / self.resolution_m + 0.5).astype(int)
        iy = np.floor((xy[:, 1] - self.y_m[0]) / self.resolution_m + 0.5).astype(int)
        inside = (0 <= ix) & (ix < self.free.shape[1]) & (0 <= iy) & (iy < self.free.shape[0])
        free = np.zeros(len(xy), dtype=bool)
        height = np.full(len(xy), np.nan, dtype=np.float32)
        free[inside] = self.free[iy[inside], ix[inside]]
        height[inside] = self.height_m[iy[inside], ix[inside]]
        return free, height

    def lookup_street(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        ix = np.floor((xy[:, 0] - self.x_m[0]) / self.resolution_m + 0.5).astype(int)
        iy = np.floor((xy[:, 1] - self.y_m[0]) / self.resolution_m + 0.5).astype(int)
        inside = (0 <= ix) & (ix < self.street.shape[1]) & (0 <= iy) & (iy < self.street.shape[0])
        on_street = np.zeros(len(xy), dtype=bool)
        on_street[inside] = self.street[iy[inside], ix[inside]]
        return on_street

    def candidates(self, streets_only: bool = False) -> np.ndarray:
        mask = self.street if (streets_only and np.any(self.street)) else self.free
        iy, ix = np.nonzero(mask)
        return np.column_stack((self.x_m[ix], self.y_m[iy]))

    def sensor_candidates(self) -> np.ndarray:
        iy, ix = np.nonzero(self.sensor_area)
        return np.column_stack((self.x_m[ix], self.y_m[iy]))


def build_walkable_map(
    x_m: np.ndarray,
    y_m: np.ndarray,
    height_m: np.ndarray,
    street: np.ndarray,
    walkable: np.ndarray,
    resolution_m: float,
    erosion_iterations: int,
    min_cells: int,
) -> WalkableMap | None:
    if erosion_iterations:
        walkable = binary_erosion(walkable, iterations=erosion_iterations)
        street = street & walkable
    if walkable.sum() < min_cells:
        return None

    # Rasterised ground often touches only diagonally or has one-cell gaps.
    # Restrict to cells with a valid height so closing never creates NaN-height positions.
    neighbourhood = np.ones((3, 3), dtype=bool)
    connected = (walkable | binary_closing(walkable, structure=neighbourhood)) & np.isfinite(height_m)
    components, _ = label(connected, structure=neighbourhood)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    if sizes.max() < min_cells:
        return None

    main = components == sizes.argmax()
    return WalkableMap(
        x_m=x_m,
        y_m=y_m,
        height_m=height_m,
        free=main,
        street=street & main,
        sensor_area=walkable,
        resolution_m=resolution_m,
    )


@dataclass
class PrecomputedSceneMap:
    x_m: np.ndarray
    y_m: np.ndarray
    height_m: np.ndarray
    ground: np.ndarray
    resolution_m: float

    def extract_roi(
        self,
        center: tuple[float, float],
        roi_half_size_m: float,
        erosion_iterations: int = 0,
        min_walkable_cells: int = 1,
    ) -> WalkableMap | None:
        """Fast array slice of a localized ROI from the precomputed full-scene grid."""
        n = int(np.floor(2.0 * roi_half_size_m / self.resolution_m))
        x0 = center[0] - roi_half_size_m
        y0 = center[1] - roi_half_size_m

        ix0 = int(np.floor((x0 - self.x_m[0]) / self.resolution_m + 0.5))
        iy0 = int(np.floor((y0 - self.y_m[0]) / self.resolution_m + 0.5))
        ix1 = ix0 + n
        iy1 = iy0 + n

        if ix0 < 0 or iy0 < 0 or ix1 > len(self.x_m) or iy1 > len(self.y_m):
            return None

        sub_ground = self.ground[iy0:iy1, ix0:ix1].copy()
        return build_walkable_map(
            x_m=self.x_m[ix0:ix1].copy(),
            y_m=self.y_m[iy0:iy1].copy(),
            height_m=self.height_m[iy0:iy1, ix0:ix1].copy(),
            street=sub_ground,           # no street tags in built-in scenes: street == ground
            walkable=sub_ground.copy(),
            resolution_m=self.resolution_m,
            erosion_iterations=erosion_iterations,
            min_cells=min_walkable_cells,
        )


def _scene_xy_bounds(scene: rt.Scene) -> tuple[float, float, float, float]:
    bbox = scene.mi_scene.bbox()
    return float(bbox.min.x), float(bbox.max.x), float(bbox.min.y), float(bbox.max.y)


def _axis_center_range(lo: float, hi: float, margin: float) -> tuple[float, float]:
    """Allowed ROI-center range on one axis; degenerate (scene smaller than ROI) -> scene midpoint."""
    c_lo, c_hi = lo + margin, hi - margin
    if c_hi < c_lo:
        mid = 0.5 * (lo + hi)
        return mid, mid
    return c_lo, c_hi


def _find_terrain(scene: rt.Scene):
    """Terrain = merged shape with the largest XY footprint."""
    def footprint(shape):
        b = shape.bbox()
        return (b.max.x - b.min.x) * (b.max.y - b.min.y)
    return mi.ShapePtr(max(scene.mi_scene.shapes(), key=footprint))


def _raycast_grid(
    scene: rt.Scene,
    x_m: np.ndarray,
    y_m: np.ndarray,
    terrain,
    cfg: DataConfig,
    ray_batch_size: int = 250_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-down ray cast; returns (surface height, ground mask) with shape (len(y_m), len(x_m))."""
    bbox = scene.mi_scene.bbox()
    z_top = float(bbox.max.z) + 10.0
    ground_z = float(bbox.min.z)
    xx, yy = np.meshgrid(x_m, y_m)
    x_flat = xx.ravel().astype(np.float32)
    y_flat = yy.ravel().astype(np.float32)
    total = x_flat.size

    height = np.full(total, np.nan, dtype=np.float32)
    ground = np.zeros(total, dtype=bool)
    for start in range(0, total, ray_batch_size):
        end = min(start + ray_batch_size, total)
        origins = mi.Point3f(x_flat[start:end], y_flat[start:end],
                             np.full(end - start, z_top, dtype=np.float32))
        hits = scene.mi_scene.ray_intersect(mi.Ray3f(origins, mi.Vector3f(0, 0, -1)))
        valid = np.asarray(hits.is_valid().numpy())
        h = np.where(valid, z_top - np.asarray(hits.t.numpy()), np.nan).astype(np.float32)
        on_terrain = np.asarray((hits.shape == terrain).numpy())
        height[start:end] = h
        ground[start:end] = valid & (on_terrain | (np.abs(h - ground_z) <= cfg.ground_tolerance_m))
    return height.reshape(xx.shape), ground.reshape(xx.shape)


def _precomputed_cache_path(cfg: DataConfig) -> Path:
    name = (f"{cfg.scene_name}_res{cfg.grid_resolution_m:g}_roi{cfg.roi_half_size_m:g}"
            f"_tol{cfg.ground_tolerance_m:g}.npz")
    return cfg.walkable_cache_dir / name


def build_precomputed_map(scene: rt.Scene, cfg: DataConfig) -> PrecomputedSceneMap:
    """Ray-cast the whole scene once (padded so every valid ROI fits inside the grid)."""
    min_x, max_x, min_y, max_y = _scene_xy_bounds(scene)
    margin, res = cfg.roi_half_size_m, cfg.grid_resolution_m
    cx_lo, cx_hi = _axis_center_range(min_x, max_x, margin)
    cy_lo, cy_hi = _axis_center_range(min_y, max_y, margin)
    x_lo, x_hi = min(min_x, cx_lo - margin), max(max_x, cx_hi + margin)
    y_lo, y_hi = min(min_y, cy_lo - margin), max(max_y, cy_hi + margin)

    nx, ny = int(np.ceil((x_hi - x_lo) / res)), int(np.ceil((y_hi - y_lo) / res))
    x_m = x_lo + (np.arange(nx) + 0.5) * res
    y_m = y_lo + (np.arange(ny) + 0.5) * res

    height, ground = _raycast_grid(scene, x_m, y_m, _find_terrain(scene), cfg)
    return PrecomputedSceneMap(x_m=x_m, y_m=y_m, height_m=height, ground=ground, resolution_m=res)


def load_scene_and_walkable_map(cfg: DataConfig) -> tuple[rt.Scene, PrecomputedSceneMap | None]:
    """Load built-in Sionna scene with merge_shapes=True and load/build its cached walkable map."""
    scene = load_scene(getattr(rt.scene, cfg.scene_name), merge_shapes=True)
    scene.frequency = cfg.frequency_hz
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    precomputed: PrecomputedSceneMap | None = None
    if cfg.use_precomputed_walkable_map:
        cache_file = _precomputed_cache_path(cfg)
        bbox = scene.mi_scene.bbox()
        bbox_arr = np.array([bbox.min.x, bbox.min.y, bbox.min.z,
                             bbox.max.x, bbox.max.y, bbox.max.z], dtype=np.float64)
        if cache_file.exists():
            with np.load(cache_file) as data:
                if np.allclose(data["bbox"], bbox_arr, atol=1e-3):
                    precomputed = PrecomputedSceneMap(
                        x_m=data["x_m"], y_m=data["y_m"], height_m=data["height_m"],
                        ground=data["ground"], resolution_m=float(data["resolution_m"]),
                    )
        if precomputed is None and cfg.cache_walkable_map_if_missing:
            precomputed = build_precomputed_map(scene, cfg)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_file, x_m=precomputed.x_m, y_m=precomputed.y_m,
                height_m=precomputed.height_m, ground=precomputed.ground,
                resolution_m=np.float32(precomputed.resolution_m), bbox=bbox_arr,
            )
            print(f"Cached precomputed walkable map -> {cache_file}")
    return scene, precomputed


def sample_episode_grid(
    scene: rt.Scene,
    cfg: DataConfig,
    rng: np.random.Generator,
    precomputed_map: PrecomputedSceneMap | None = None,
    max_retries: int = 100,
) -> WalkableMap:
    """
    Sample a localized ROI inside the scene bounds.
    Uses fast slicing from `precomputed_map` when available, or falls back to ray-casting.
    """
    min_x, max_x, min_y, max_y = _scene_xy_bounds(scene)
    margin = cfg.roi_half_size_m
    cx_lo, cx_hi = _axis_center_range(min_x, max_x, margin)
    cy_lo, cy_hi = _axis_center_range(min_y, max_y, margin)

    n = int(np.floor(2 * cfg.roi_half_size_m / cfg.grid_resolution_m))
    if n < 2:
        raise ValueError("ROI too small for grid resolution")

    terrain = None if precomputed_map is not None else _find_terrain(scene)
    # "auto" and "manual" are deterministic: retrying cannot change the outcome.
    attempts = max_retries if cfg.roi_mode == "random" else 1

    for _ in range(attempts):
        if cfg.roi_mode == "random":
            center = (rng.uniform(cx_lo, cx_hi), rng.uniform(cy_lo, cy_hi))
        elif cfg.roi_mode == "auto":
            center = ((min_x + max_x) / 2, (min_y + max_y) / 2)
        else:
            center = cfg.roi_center_xy_m

        if precomputed_map is not None:
            grid = precomputed_map.extract_roi(
                center=center,
                roi_half_size_m=cfg.roi_half_size_m,
                erosion_iterations=cfg.erosion_iterations,
                min_walkable_cells=cfg.n_sensors,
            )
        else:
            offsets = -cfg.roi_half_size_m + (np.arange(n) + 0.5) * cfg.grid_resolution_m
            x_m, y_m = offsets + center[0], offsets + center[1]
            height, ground = _raycast_grid(scene, x_m, y_m, terrain, cfg)
            grid = build_walkable_map(
                x_m=x_m, y_m=y_m, height_m=height,
                street=ground, walkable=ground.copy(),
                resolution_m=cfg.grid_resolution_m,
                erosion_iterations=cfg.erosion_iterations,
                min_cells=cfg.n_sensors,
            )
        if grid is not None:
            return grid

    raise ValueError(
        f"Could not find a valid walkable ground with >= {cfg.n_sensors} cells after {attempts} "
        f"attempt(s) in '{cfg.scene_name}'. Adjust ROI size, ground tolerance or roi_mode/center."
    )


def generate_trajectories(grids: list[WalkableMap], cfg: DataConfig, rng: np.random.Generator):
    """Generate jammer trajectories (street preference is a no-op: street == free here)."""
    positions = np.empty((cfg.episodes, cfg.n_steps, 3), dtype=np.float32)
    step = cfg.speed_mps * cfg.dt_s
    checks = max(3, int(np.ceil(step / (cfg.grid_resolution_m / 2))) + 1)

    turn_offsets = np.concatenate([
        np.linspace(-0.25, 0.25, 9),
        np.linspace(-np.pi / 2, np.pi / 2, 13),
        np.linspace(-np.pi, np.pi, 16),
    ])

    for e in range(cfg.episodes):
        grid = grids[e]
        use_streets = cfg.prefer_streets_for_jammer and np.any(grid.street)
        candidates = grid.candidates(streets_only=use_streets)
        xy = candidates[rng.integers(len(candidates))].copy()
        heading = rng.uniform(0, 2 * np.pi)

        for t in range(cfg.n_steps):
            _, z = grid.lookup(xy)
            positions[e, t] = (*xy, z[0] + cfg.jammer_height_m)
            if t == cfg.n_steps - 1 or step == 0:
                continue

            moved = False
            best_fallback = None

            jitter = rng.normal(0, cfg.heading_std_rad)
            for scale in (1.0, 0.5, 0.25):
                for idx, delta_angle in enumerate(turn_offsets):
                    angle = heading + jitter + delta_angle if idx < 9 else heading + delta_angle
                    move = scale * step * np.array([np.cos(angle), np.sin(angle)])
                    samples = xy + np.linspace(0, 1, checks)[:, None] * move

                    if not grid.lookup(samples)[0].all():
                        continue

                    if use_streets:
                        if grid.lookup_street(samples).all():
                            xy, heading = xy + move, angle
                            moved = True
                            break
                        elif best_fallback is None:
                            best_fallback = (xy + move, angle)
                    else:
                        xy, heading = xy + move, angle
                        moved = True
                        break
                if moved:
                    break

            if not moved and best_fallback is not None:
                xy, heading = best_fallback

    velocity = np.zeros_like(positions)
    velocity[:, 1:] = np.diff(positions, axis=1) / cfg.dt_s
    return positions, velocity


def sample_sensor_layout(
    grid: WalkableMap,
    cfg: DataConfig,
    rng: np.random.Generator,
    placement_mode: PlacementType,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = grid.sensor_candidates()
    if not 1 <= cfg.n_sensors <= len(candidates):
        raise ValueError("Invalid n_sensors")

    if placement_mode == "random":
        chosen = rng.choice(len(candidates), cfg.n_sensors, replace=False)
    elif placement_mode == "lhs":
        sampler = qmc.LatinHypercube(d=2, seed=rng)
        unit_samples = sampler.random(n=cfg.n_sensors)

        mins = candidates.min(axis=0)
        maxs = candidates.max(axis=0)
        target_xy = mins + unit_samples * (maxs - mins)

        cost_matrix = cdist(target_xy, candidates)
        _, chosen = linear_sum_assignment(cost_matrix)
    else:  # "spread"
        chosen = [int(rng.integers(len(candidates)))]
        distances = np.sum((candidates - candidates[chosen[0]]) ** 2, axis=1)
        for _ in range(cfg.n_sensors - 1):
            distances[chosen] = -1
            chosen.append(int(np.argmax(distances)))
            distances = np.minimum(
                distances, np.sum((candidates - candidates[chosen[-1]]) ** 2, axis=1)
            )

    xy = candidates[chosen]
    _, z = grid.lookup(xy)
    sensors = np.column_stack((xy, z + cfg.sensor_height_m)).astype(np.float32)
    k = min(max(0, cfg.graph_neighbors), cfg.n_sensors - 1)
    edges = np.empty((2, 0), dtype=np.int64)
    if k:
        _, nearest = cKDTree(sensors[:, :2]).query(sensors[:, :2], k=k + 1)
        src, dst = np.repeat(np.arange(cfg.n_sensors), k), nearest[:, 1:].ravel()
        pairs = np.vstack((np.column_stack((src, dst)), np.column_stack((dst, src))))
        edges = np.unique(pairs, axis=0).T.astype(np.int64)
    return sensors, edges


def setup_sensors_per_episode(
    grids: list[WalkableMap],
    cfg: DataConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    modes = cfg.sensor_placements
    episode_modes = [modes[e % len(modes)] for e in rng.permutation(cfg.episodes)]

    layouts = [
        sample_sensor_layout(grids[e], cfg, rng, placement_mode=episode_modes[e])
        for e in range(cfg.episodes)
    ]
    sensors = np.stack([s for s, _ in layouts])
    edges = [edge for _, edge in layouts]
    return sensors, edges, episode_modes


def compute_edge_attributes(sensors: np.ndarray, edges: np.ndarray) -> np.ndarray:
    src, dst = edges
    delta = sensors[dst] - sensors[src]
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    return np.hstack([delta, dist, np.exp(-dist)]).astype(np.float32)


def _path_statistics(paths, n_rx: int, n_tx: int):
    """Reduce per-path RT tensors on the active Dr.Jit backend; transfer only (n_rx, n_tx)."""
    valid = paths.valid
    shape = tuple(valid.shape)
    if len(shape) != 3 or shape[:2] != (n_rx, n_tx):
        raise RuntimeError(f"Unexpected validity shape: {shape}, expected ({n_rx}, {n_tx}, P)")
    if shape[-1] == 0:
        return (
            np.zeros((n_rx, n_tx), np.float32),
            np.zeros((n_rx, n_tx), bool),
            np.zeros((n_rx, n_tx), np.int32),
        )

    def no_antenna_axes(tensor, dtype):
        if tuple(tensor.shape) == shape:
            return tensor
        if tuple(tensor.shape) != (n_rx, 1, n_tx, 1, shape[-1]):
            raise RuntimeError(f"Unexpected path tensor shape: {tensor.shape}")
        return dr.reshape(dtype, tensor, shape)

    real, imag = (no_antenna_axes(x, mi.TensorXf) for x in paths.a)
    gain = dr.sum(dr.select(valid, real * real + imag * imag, 0.0), axis=-1)

    interactions = paths.interactions
    direct = valid if interactions.shape[0] == 0 else (
        valid & no_antenna_axes(dr.all(interactions == 0, axis=0), mi.TensorXb)
    )
    los = dr.sum(dr.select(direct, 1, 0), axis=-1) > 0
    count = dr.sum(dr.select(valid, 1, 0), axis=-1)
    return tuple(np.asarray(x.numpy()).reshape(n_rx, n_tx) for x in (gain, los, count))


def simulate_links(
    scene: rt.Scene,
    positions: np.ndarray,
    sensors: np.ndarray,
    cfg: DataConfig,
    checkpoint: Path | None = None,
):
    """Simulate (E, T, N) links in ONE PathSolver call per episode; via reciprocity the side with fewer points transmits."""
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (E, T, 3)")
    E, T, _ = positions.shape
    N = cfg.n_sensors
    if sensors.shape != (E, N, 3) or min(E, T, N) < 1:
        raise ValueError("sensors must have shape (E, N, 3) with positive dimensions")
    if not np.isfinite(positions).all() or not np.isfinite(sensors).all():
        raise ValueError("Non-finite sensor or jammer positions")

    outputs = {
        key: np.zeros((E, T, N), dtype)
        for key, dtype in (("path_gain_linear", np.float32), ("los", bool), ("num_paths", np.int32))
    }
    state = json.dumps(
        {**asdict(cfg), "overwrite": None, "link_solver": "reciprocal_rx_chunked_v1"},
        default=str, sort_keys=True,
    )
    first = 0
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint) as saved:
            if str(saved["config_json"]) == state:
                first = int(saved["episodes_done"])
                for key in outputs:
                    outputs[key][:] = saved[key]
        print(f"Checkpoint {checkpoint}: resuming at episode {first} of {E}")

    scene.remove(list(scene.transmitters))
    scene.remove(list(scene.receivers))

    jammer_tx = N > T
    tx_points, rx_points = (positions, sensors) if jammer_tx else (sensors, positions)
    n_tx, n_rx = tx_points.shape[1], rx_points.shape[1]
    chunk = max(1, min(cfg.rx_chunk_size, n_rx))
    calls_per_episode = (n_rx + chunk - 1) // chunk
    tx_slots = [
        Transmitter(
            name=f"tx_{i:03d}",
            position=tx_points[0, i].tolist(),
            power_dbm=cfg.tx_power_max_dbm,  # irrelevant for gain; RSSI power is applied later
        )
        for i in range(n_tx)
    ]
    rx_slots = [
        Receiver(
            name=f"rx_{i:03d}",
            position=rx_points[0, i].tolist(),
        )
        for i in range(chunk)
    ]
    scene.add(tx_slots)
    scene.add(rx_slots)

    solver = PathSolver(deterministic=True)
    start_time = perf_counter()

    try:
        with tqdm(
            total=E,
            initial=first,
            desc=f"Ray tracing reciprocal ({cfg.scene_name})",
            file=sys.stdout,
            dynamic_ncols=True,
        ) as progress:
            for e in range(first, E):
                for tx, pos in zip(tx_slots, tx_points[e]):
                    tx.position = mi.Point3f(*map(float, pos))

                gain_e = np.zeros((n_rx, n_tx), np.float32)
                los_e = np.zeros((n_rx, n_tx), bool)
                count_e = np.zeros((n_rx, n_tx), np.int32)
                for start in range(0, n_rx, chunk):
                    batch = rx_points[e, start:start + chunk]
                    k = len(batch)
                    # Pad the last chunk so the number of RX slots stays constant.
                    padded = np.concatenate([batch, np.repeat(batch[-1:], chunk - k, axis=0)])
                    for rx, pos in zip(rx_slots, padded):
                        rx.position = mi.Point3f(*map(float, pos))

                    paths = solver(
                        scene,
                        max_depth=cfg.max_depth,
                        samples_per_src=cfg.samples_per_src,
                        max_num_paths_per_src=cfg.max_num_paths_per_src,
                        synthetic_array=True,
                        los=True,
                        specular_reflection=True,
                        diffuse_reflection=False,
                        refraction=False,
                        diffraction=cfg.diffraction,
                        seed=cfg.seed + e,
                    )
                    gain, los, count = _path_statistics(paths, n_rx=chunk, n_tx=n_tx)
                    gain_e[start:start + k] = gain[:k]
                    los_e[start:start + k] = los[:k]
                    count_e[start:start + k] = count[:k]
                    # Release GPU/Dr.Jit memory after every call.
                    del paths
                    dr.sync_thread()
                    dr.flush_malloc_cache()

                if jammer_tx:
                    gain_e, los_e, count_e = gain_e.T, los_e.T, count_e.T
                outputs["path_gain_linear"][e] = gain_e
                outputs["los"][e] = los_e
                outputs["num_paths"][e] = count_e
                progress.update()

                if checkpoint is not None and (e + 1) % cfg.chunk_episodes == 0 and e + 1 < E:
                    with open(checkpoint.with_suffix(".tmp"), "wb") as file:
                        np.savez(file, config_json=state, episodes_done=e + 1, **outputs)
                    checkpoint.with_suffix(".tmp").replace(checkpoint)
    finally:
        scene.remove([tx.name for tx in tx_slots])
        scene.remove([rx.name for rx in rx_slots])

    elapsed = perf_counter() - start_time
    done_episodes = max(1, E - first)
    print(
        f"Solver time: {elapsed:.2f} s | {1000 * elapsed / (done_episodes * T):.2f} ms/position"
        f" | Calls: {done_episodes * calls_per_episode} (rx_chunk={chunk}, {'jammer' if jammer_tx else 'sensors'} transmit)"
        f" | Backend: {mi.variant()}"
    )
    return outputs


def output_path(cfg: DataConfig) -> Path:
    name = cfg.output_name or f"{cfg.scene_name}_seed{cfg.seed}.h5"
    if Path(name).name != name or not name.endswith(".h5"):
        raise ValueError("output_name must be an .h5 filename, not a path")
    return cfg.output_dir / name


def save_dataset(
    cfg: DataConfig,
    grids: list[WalkableMap],
    sensors: np.ndarray,
    edges: list[np.ndarray],
    episode_modes: list[str],
    positions: np.ndarray,
    velocities: np.ndarray,
    tx_power_dbm: np.ndarray,
    measurements: dict,
    rng: np.random.Generator,
    split_tag: str = "mixed",
) -> Path:
    """Write compressed HDF5 with episode-specific graphs in packed COO format."""
    E, T, N = cfg.episodes, cfg.n_steps, cfg.n_sensors
    if sensors.shape != (E, N, 3) or positions.shape != (E, T, 3):
        raise ValueError("Unexpected sensor or jammer positions shape")
    if velocities.shape != positions.shape or len(edges) != E or tx_power_dbm.shape != (E,):
        raise ValueError("Unexpected velocities, tx_power_dbm, or number of graphs")

    edge_arrays = [np.asarray(edge, dtype=np.int64) for edge in edges]
    for edge in edge_arrays:
        if edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError("Each edge_index must have shape (2, M_e)")
        if edge.size and (edge.min() < 0 or edge.max() >= N):
            raise ValueError("Graph references an invalid sensor index")

    edge_ptr = np.r_[0, np.cumsum([edge.shape[1] for edge in edge_arrays])].astype(np.int64)
    edge_index = np.concatenate(edge_arrays, axis=1)
    edge_attr = np.concatenate(
        [compute_edge_attributes(sensors[e], edges[e]) for e in range(E)], axis=0
    )

    map_free = np.stack([g.free for g in grids])        # (E, H, W)
    map_street = np.stack([g.street for g in grids])    # (E, H, W)
    map_height = np.stack([g.height_m for g in grids])  # (E, H, W)
    map_x_m = np.stack([g.x_m for g in grids])          # (E, W)
    map_y_m = np.stack([g.y_m for g in grids])          # (E, H)

    perm = rng.permutation(cfg.episodes)
    n_test = (
        min(cfg.episodes - 1, max(1, round(cfg.episodes * cfg.test_fraction)))
        if cfg.episodes > 1 and cfg.test_fraction > 0
        else 0
    )

    datasets = {
        "sensors/positions": sensors,
        "sensors/placement_modes": np.asarray(episode_modes, dtype=h5py.string_dtype("utf-8")),
        "graph/edge_index": edge_index,
        "graph/edge_attr": edge_attr,
        "graph/edge_ptr": edge_ptr,
        "jammer/positions": positions,
        "jammer/velocities": velocities,
        "jammer/tx_power_dbm": tx_power_dbm,
        "jammer/time_s": np.arange(T, dtype=np.float32) * cfg.dt_s,
        **{f"measurements/{name}": data for name, data in measurements.items()},
        "map/free": map_free,
        "map/street": map_street,
        "map/surface_height_m": map_height,
        "map/x_m": map_x_m,
        "map/y_m": map_y_m,
        "split/train_episodes": np.sort(perm[n_test:]),
        "split/test_episodes": np.sort(perm[:n_test]),
    }

    output = output_path(cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not cfg.overwrite:
        raise FileExistsError(f"{output} already exists (use --overwrite to replace it)")
    partial = output.with_suffix(".partial.h5")
    with h5py.File(partial, "w") as file:
        cfg_dict = asdict(cfg)
        cfg_dict["sensor_placements"] = list(cfg.sensor_placements)
        file.attrs["config_json"] = json.dumps(cfg_dict, default=str, sort_keys=True)
        for key, value in cfg_dict.items():
            if isinstance(value, Path):
                file.attrs[key] = str(value)
            elif isinstance(value, (list, tuple)):
                file.attrs[key] = json.dumps(value)
            else:
                file.attrs[key] = value
        file.attrs.update(
            split_tag=split_tag,
            axis_order="episode,time_step,sensor",
            graph_format="packed_coo_with_edge_ptr",
            rssi_model="incoherent_path_power_sum",
            rt_reciprocity="jammer_tx_sensors_rx" if cfg.n_sensors > cfg.n_steps else "sensors_tx_jammer_rx",
            scene_source="sionna_builtin",
            map_semantics="street_equals_free_no_osm_tags",
            mitsuba_variant=mi.variant(),
            sionna_rt_version=getattr(rt, "__version__", "unknown"),
        )
        for name, value in datasets.items():
            chunks = None
            if name in ("sensors/positions", "jammer/positions", "jammer/velocities") or name.startswith("measurements/"):
                chunks = (min(E, cfg.chunk_episodes), *value.shape[1:])
            create_kwargs = {"chunks": chunks} if chunks else {}
            if value.dtype.kind != "O":
                create_kwargs.update(compression="gzip", compression_opts=4, shuffle=True)
            file.create_dataset(name, data=value, **create_kwargs)
        file["graph/edge_index"].attrs["axes"] = "source_or_target,edge"
        file["graph/edge_attr"].attrs["columns"] = "dx_m,dy_m,dz_m,distance_m,exp_weight"
        file["graph/edge_ptr"].attrs["description"] = "Edges for episode e: edge_ptr[e]:edge_ptr[e+1]"
    partial.replace(output)
    return output


def parse_config(argv=None) -> DataConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", type=Path, help="Optional JSON file containing DataConfig fields")
    defaults = DataConfig()
    valid_placements = get_args(PlacementType)
    valid_scenes = get_args(SceneName)

    for field in fields(defaults):
        value = getattr(defaults, field.name)
        opts = {"default": None, "help": f"Default: {value}"}
        if isinstance(value, bool):
            opts["action"] = argparse.BooleanOptionalAction
        elif field.name == "sensor_placements":
            opts.update(type=str, nargs="+", choices=valid_placements)
        elif isinstance(value, tuple):
            opts.update(type=float, nargs=len(value), metavar=("X", "Y"))
        else:
            opts["type"] = type(value)
            if choices := get_args(field.type):
                opts["choices"] = choices
        parser.add_argument(f"--{field.name.replace('_', '-')}", dest=field.name, **opts)

    args = vars(parser.parse_args(argv))
    config_file = args.pop("config")
    data = {}
    if config_file:
        data = json.loads(config_file.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            parser.error("JSON configuration must be an object")
        unknown = set(data) - {field.name for field in fields(defaults)}
        if unknown:
            parser.error(f"Unknown configuration keys: {sorted(unknown)}")

    data.update({name: value for name, value in args.items() if value is not None})
    for path_key in ("output_dir", "walkable_cache_dir"):
        if path_key in data:
            data[path_key] = Path(data[path_key])
    if "roi_center_xy_m" in data:
        data["roi_center_xy_m"] = tuple(data["roi_center_xy_m"])
    if "sensor_placements" in data:
        data["sensor_placements"] = tuple(data["sensor_placements"])
    cfg = DataConfig(**data)

    if (
        min(cfg.episodes, cfg.n_steps, cfg.n_sensors, cfg.batch_size, cfg.rx_chunk_size, cfg.samples_per_src, cfg.max_num_paths_per_src, cfg.chunk_episodes) < 1
        or min(cfg.frequency_hz, cfg.dt_s, cfg.roi_half_size_m, cfg.grid_resolution_m) <= 0
        or cfg.tx_power_min_dbm > cfg.tx_power_max_dbm
        or cfg.max_depth < 0
        or cfg.graph_neighbors < 0
        or cfg.erosion_iterations < 0
        or cfg.speed_mps < 0
        or cfg.rssi_noise_std_db < 0
        or not 0 <= cfg.test_fraction < 1
        or cfg.scene_name not in valid_scenes
        or not cfg.sensor_placements
        or any(p not in valid_placements for p in cfg.sensor_placements)
        or cfg.roi_mode not in get_args(DataConfig.__dataclass_fields__["roi_mode"].type)
    ):
        parser.error("Invalid configuration values; check ranges and scene/placement choices")
    output_path(cfg)  # Validate the output filename before starting ray tracing.
    return cfg


def compute_wcl_position(sensors: np.ndarray, rssi: np.ndarray, detected: np.ndarray) -> np.ndarray:
    """Weighted-centroid localisation per episode and time step."""
    power_linear = np.where(detected, 10.0 ** (rssi / 10.0), 0.0)
    total_power = np.sum(power_linear, axis=-1, keepdims=True)

    weights = np.divide(power_linear, total_power, out=np.zeros_like(power_linear), where=total_power > 0)
    wcl_pos = np.sum(weights[..., None] * sensors[:, None, :, :], axis=2)

    # Fallback: no sensor detects the jammer at this step -> geometric sensor centroid.
    no_detection = total_power.squeeze(-1) == 0
    if np.any(no_detection):
        geom_center = np.mean(sensors, axis=1)
        ep_idx, _ = np.nonzero(no_detection)
        wcl_pos[no_detection] = geom_center[ep_idx]

    return wcl_pos.astype(np.float32)


def add_measurements_with_mask(
    links: dict,
    sensors: np.ndarray,
    edges: list[np.ndarray],
    cfg: DataConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    E, T, N = links["path_gain_linear"].shape
    gain = links["path_gain_linear"]
    gain_db = np.full(gain.shape, np.nan, dtype=np.float32)
    np.log10(gain, where=gain > 0, out=gain_db)
    gain_db *= 10.0

    tx_power_dbm = rng.uniform(
        cfg.tx_power_min_dbm, cfg.tx_power_max_dbm, size=E
    ).astype(np.float32)
    rssi = tx_power_dbm[:, None, None] + gain_db

    if cfg.rssi_noise_std_db > 0:
        rssi += rng.normal(0, cfg.rssi_noise_std_db, size=gain.shape)

    detected_mask = (np.isfinite(rssi) & (rssi >= cfg.sensitivity_dbm)).astype(np.uint8)
    rssi_dbm_nan = np.where(detected_mask == 1, rssi, np.nan).astype(np.float32)
    rssi_dbm_clamped = np.where(detected_mask == 1, rssi, cfg.sensitivity_dbm).astype(np.float32)

    wcl_positions = compute_wcl_position(sensors, rssi_dbm_clamped, detected_mask.astype(bool))
    dist_to_wcl = np.linalg.norm(
        sensors[:, None, :, :] - wcl_positions[:, :, None, :], axis=-1
    ).astype(np.float32)

    rssi_diff_neighbor = np.zeros((E, T, N), dtype=np.float32)
    for e in range(E):
        edge_idx = edges[e]
        if edge_idx.size > 0:
            src, dst = edge_idx[0], edge_idx[1]
            neighbor_means = np.zeros((T, N), dtype=np.float32)
            counts = np.zeros(N, dtype=np.float32)
            for s, d in zip(src, dst):
                neighbor_means[:, s] += rssi_dbm_clamped[e, :, d]
                counts[s] += 1.0
            counts[counts == 0] = 1.0
            neighbor_means /= counts
            rssi_diff_neighbor[e] = rssi_dbm_clamped[e] - neighbor_means

    rssi_time_gradient = np.zeros((E, T, N), dtype=np.float32)
    rssi_time_gradient[:, 1:, :] = np.diff(rssi_dbm_clamped, axis=1)

    return tx_power_dbm, {
        **links,
        "path_gain_db": gain_db,
        "rssi_dbm": rssi_dbm_nan,
        "rssi_dbm_clamped": rssi_dbm_clamped,
        "detected_mask": detected_mask,
        "wcl_positions": wcl_positions,
        "dist_to_wcl": dist_to_wcl,
        "rssi_diff_neighbor": rssi_diff_neighbor,
        "rssi_time_gradient": rssi_time_gradient,
    }


def generate_scene_dataset(cfg: DataConfig, split_tag: str = "mixed") -> Path:
    rng_env = np.random.default_rng(cfg.seed)
    scene, precomputed_map = load_scene_and_walkable_map(cfg)

    grids = [
        sample_episode_grid(scene, cfg, rng_env, precomputed_map=precomputed_map)
        for _ in range(cfg.episodes)
    ]

    rng_traj = np.random.default_rng(cfg.seed + 1)
    rng_sens = np.random.default_rng(cfg.seed)
    rng_meas = np.random.default_rng(cfg.seed + 2)
    rng_save = np.random.default_rng(cfg.seed + 3)

    positions, velocities = generate_trajectories(grids, cfg, rng_traj)
    sensors, edges, episode_modes = setup_sensors_per_episode(grids, cfg, rng_sens)
    checkpoint = output_path(cfg).with_suffix(".links.npz")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    links = simulate_links(scene, positions, sensors, cfg, checkpoint)
    tx_power_dbm, measurements = add_measurements_with_mask(links, sensors, edges, cfg, rng_meas)

    output = save_dataset(
        cfg, grids, sensors, edges, episode_modes, positions, velocities, tx_power_dbm,
        measurements, rng_save, split_tag=split_tag,
    )
    checkpoint.unlink(missing_ok=True)
    print(f"Saved [{split_tag}]: {output}")
    return output


def main(argv=None) -> Path:
    cfg = parse_config(argv)
    output = output_path(cfg)
    if output.exists() and not cfg.overwrite:
        raise FileExistsError(f"{output} already exists (use --overwrite to replace it)")
    return generate_scene_dataset(cfg)


def generate_multi_scene_dataset(
    train_scenes: list[str] = ["munich", "florence", "san_francisco"],
    in_dist_test_scenes: list[str] | None = None,
    ood_test_scenes: list[str] = ["etoile"],
    train_episodes_per_scene: int = 200,
    test_episodes_per_scene: int = 50,
    output_dir: str = "data/multi_scene_ds",
    roi_mode: Literal["manual", "auto", "random"] = "random",
):
    out_path = Path(output_dir)
    if in_dist_test_scenes is None:
        in_dist_test_scenes = list(train_scenes)

    jobs: list[tuple[str, str, int, float, int]] = []
    for idx, scene_name in enumerate(train_scenes):
        jobs.append((scene_name, "train", train_episodes_per_scene, 0.0, 10_000 + idx * 100))
    for idx, scene_name in enumerate(in_dist_test_scenes):
        jobs.append((scene_name, "test_id", test_episodes_per_scene, 0.0, 20_000 + idx * 100))
    for idx, scene_name in enumerate(ood_test_scenes):
        jobs.append((scene_name, "test_ood", test_episodes_per_scene, 0.0, 30_000 + idx * 100))

    print(f"Train scenes ({len(train_scenes)}):          {train_scenes}")
    print(f"In-Dist Test scenes ({len(in_dist_test_scenes)}):  {in_dist_test_scenes}")
    print(f"OOD Test scenes ({len(ood_test_scenes)}):      {ood_test_scenes}")

    for scene_name, split_tag, n_episodes, test_frac, seed in jobs:
        split_dir = out_path / split_tag
        split_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n--- Processing Scene: {scene_name} | Split: {split_tag} ({n_episodes} episodes) ---")

        cfg = DataConfig(
            scene_name=scene_name,
            frequency_hz=1.57542e9,
            tx_power_min_dbm=10.0,
            tx_power_max_dbm=30.0,
            sensitivity_dbm=-110.0,
            rssi_noise_std_db=0.0,
            max_depth=3,
            diffraction=True,
            samples_per_src=20_000,
            max_num_paths_per_src=250_000,
            roi_center_xy_m=(0.0, 0.0),
            roi_half_size_m=500.0,
            roi_mode=roi_mode,
            grid_resolution_m=2.0,
            ground_tolerance_m=0.5,
            erosion_iterations=0,
            include_parks_as_walkable=True,
            prefer_streets_for_jammer=True,
            n_sensors=20,
            sensor_height_m=1.5,
            jammer_height_m=1.5,
            sensor_placements=("spread", "random", "lhs"),
            graph_neighbors=3,
            episodes=n_episodes,
            n_steps=60,
            dt_s=1.0,
            speed_mps=5.0,
            heading_std_rad=0.25,
            seed=seed,
            test_fraction=test_frac,
            output_dir=split_dir,
            output_name=f"{scene_name}_{split_tag}.h5",
            overwrite=True,
            debug=False,
            chunk_episodes=64,
        )

        generate_scene_dataset(cfg, split_tag=split_tag)
        dr.sync_thread()
        dr.flush_malloc_cache()
        gc.collect()


if __name__ == "__main__":
    main()