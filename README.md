# GNSS Jammer Localization

Project code lives under `src/`. `src/main.py` is the local training entry point and uses Lightning for device handling, optimization, checkpointing, and logging. The default model family is the stable graph model; the earlier heatmap model remains available as a prototype option.

## Setup

```bash
uv sync
```

Enable W&B logging with `--wandb`. Set `WANDB_ENTITY` and `WANDB_PROJECT` in the environment when they differ from the defaults.

## Local Training

Run the stable graph model directly with CLI options:

```bash
uv run python -m src.main \
  --tag local-map \
  --data /path/to/graph-hdf5 \
  --train munich,florence \
  --test etoile \
  --mode map \
  --layers 4 \
  --edge-dim \
  --gauss \
  --epochs 5 \
  --wandb
```

The same options can be grouped in a YAML file and passed as the first argument:

```yaml
tag: local-map
device: cuda
wandb: true
data_view:
  data: /path/to/graph-hdf5
  train: munich,florence
  test: etoile
  mode: map
  stride: 2
  layouts: 4000
  val_layouts: 500
model:
  layers: 4
  edge_dim: true
  gauss: true
loader:
  batch_size: 8
  aug: true
training:
  epochs: 5
  seed: 0
  select: mae
```

```bash
uv run python -m src.main local-run.yaml
```

The supported graph modes are `asis`, `offset`, `map`, and `pure`. Gaussian uncertainty uses `--gauss`; conditional density heads use `--flow realnvp`, `--flow cnf`, or `--flow fm`. Checkpoints and run logs are written under `runs/<tag>/`.

For the heatmap prototype, select `--family heatmap`. Its default HDF5 files are under `new_model_architecture/data/multi_scene_ds`; override them with `--heatmap-train-files`, `--heatmap-test-files`, and `--heatmap-ood-files` (comma-separated paths). Its best checkpoint is selected by validation median error.

## Source Layout

- `src/main.py`: shared Lightning CLI for stable graph and heatmap training.
- `src/models/`: stable graph/flow models and retained earlier model implementations.
- `src/data/`: stable graph loading, heatmap loading, and data generation.
- `src/training/`: Lightning modules and retained prototype training utilities.
- `src/prototypes/heatmap/`: original heatmap/flow models, settings, and legacy reference launcher.
- `src/scripts_data/`: scene and OpenStreetMap preparation tools.
- `src/visualization/`: prediction export and visualization tools.

The separate `gnss-runs/` repository remains the YAML queue and server orchestration project. Server jobs and their result management remain there; local prototypes run through `src/main.py`.