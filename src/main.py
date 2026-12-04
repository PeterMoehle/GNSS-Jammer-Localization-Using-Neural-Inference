import argparse
from data.data_preprocessing import JammerH5Dataset
import glob
import os
import sys
from pathlib import Path

from src.models.Transformer import JammerHeatmapNet
import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from src.data.gnss_runs import GNSSGraphDataModule
from src.data.heatmap import HeatmapDataModule
from src.models.gnss_runs import (
    GNN,
    TRAINING_DEFAULTS,
    FlowGNN,
    GaussGNN,
    MapFlowGNN,
    MapGaussGNN,
    MapGNN,
)
from src.training.heatmap_lightning import HeatmapLightningModule
from src.training.lightning import GNSSLightningModule


def _config_arguments(argv):
    if not argv or not argv[0].endswith((".yaml", ".yml")):
        return argv
    config_path = Path(argv[0])
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    flattened = {}
    for key, value in config.items():
        flattened.update(value if isinstance(value, dict) else {key: value})
    flattened.pop("task", None)
    flattened.setdefault("tag", config_path.stem)
    arguments = []
    for key, value in flattened.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            arguments.append(flag)
        elif value is not False and value is not None:
            arguments.extend([flag, ",".join(map(str, value)) if isinstance(value, list) else str(value)])
    return arguments + argv[1:]


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train GNSS jammer localization models with Lightning.")
    parser.add_argument("--family", "--model-family", choices=("gnn", "heatmap"), default="gnn")
    parser.add_argument("--tag", default="local-prototype")
    parser.add_argument("--data", default="data")
    parser.add_argument("--train", default="munich,florence")
    parser.add_argument("--test", default="etoile")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--layouts", type=int, default=4000)
    parser.add_argument("--val-layouts", type=int, default=1000)
    parser.add_argument("--mode", choices=("asis", "offset", "map", "pure"), default="offset")
    parser.add_argument("--gauss", action="store_true")
    parser.add_argument("--flow", choices=("realnvp", "cnf", "fm"))
    parser.add_argument("--aug", action="store_true")
    parser.add_argument("--relrssi", action="store_true")
    parser.add_argument("--anchor", choices=("wcl", "tuned"), default="wcl")
    parser.add_argument("--select", choices=("mae", "nll"), default="mae")
    parser.add_argument("--epochs", type=int, default=TRAINING_DEFAULTS["NUM_EPOCHS"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="runs")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--init", help="state dict to start from")
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--edge-dim", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=TRAINING_DEFAULTS["BATCH_SIZE"])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--heatmap-train-files",
        default="new_model_architecture/data/multi_scene_ds/munich_train.h5,new_model_architecture/data/multi_scene_ds/florence_train.h5,new_model_architecture/data/multi_scene_ds/san_francisco_train.h5",
    )
    parser.add_argument(
        "--heatmap-test-files",
        default="new_model_architecture/data/multi_scene_ds/munich_train.h5,new_model_architecture/data/multi_scene_ds/florence_train.h5,new_model_architecture/data/multi_scene_ds/san_francisco_train.h5",
    )
    parser.add_argument(
        "--heatmap-ood-files",
        default="new_model_architecture/data/multi_scene_ds/etoile_test.h5",
    )
    parser.add_argument("--heatmap-batch-size", type=int, default=16)
    parser.add_argument("--sigma-m", type=float, default=15.0)
    parser.add_argument("--offset-weight", type=float, default=2.0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--group", default="")
    parser.add_argument("--note", default="")
    return parser.parse_args(_config_arguments(sys.argv[1:] if argv is None else argv))


def _resolve_train_cities(data_dir, train, test):
    if train != "all":
        return train
    test_cities = set(test.split(","))
    cities = {
        os.path.basename(path)[:-len("_p00.h5")]
        for path in glob.glob(os.path.join(data_dir, "*_p00.h5"))
    }
    return ",".join(sorted(cities - test_cities))


def _build_model(args):
    classes = {
        (False, False): GNN,
        (False, True): GaussGNN,
        (True, False): MapGNN,
        (True, True): MapGaussGNN,
    }
    model_class = classes[(args.mode == "map", args.gauss)]
    if args.flow:
        model_class = MapFlowGNN if args.mode == "map" else FlowGNN
    model = model_class(
        hidden_channels=args.hidden,
        num_layers=args.layers,
        edge_dim=5 if args.edge_dim else None,
        blend=args.mode != "pure",
        **({"flow": args.flow} if args.flow else {}),
    )
    if args.init:
        state = torch.load(os.path.expanduser(args.init), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    return model


def main(argv=None):
    args = _parse_args(argv)
    args.data = os.path.expanduser(args.data)
    if args.family == "gnn" and args.mode == "map" and args.anchor != "wcl":
        raise SystemExit("--mode map requires --anchor wcl")
    if args.family == "gnn" and args.aug and args.mode == "asis":
        raise SystemExit("--aug requires --mode offset, map, or pure")
    if args.family == "gnn" and args.select == "nll" and not (args.gauss or args.flow):
        raise SystemExit("--select nll requires --gauss or --flow")
    if args.family == "gnn" and args.flow and (args.gauss or args.mode == "asis"):
        raise SystemExit("--flow replaces --gauss and requires --mode offset, map, or pure")
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least one")

    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(args.threads)
    should_test = False
    if args.family == "heatmap":
        split_files = lambda value: [os.path.expanduser(path) for path in value.split(",") if path]
        data = HeatmapDataModule(
            train_files=split_files(args.heatmap_train_files),
            test_files=split_files(args.heatmap_test_files),
            ood_test_files=split_files(args.heatmap_ood_files),
            batch_size=args.heatmap_batch_size,
            workers=args.workers,
        )
        data.setup("fit")
        reference: JammerH5Dataset | None = data.reference
        if reference is None:
            raise RuntimeError("Heatmap data setup did not provide a reference dataset")

        heatmap_model = JammerHeatmapNet(
            grid_hw=reference.grid_hw,
            cell_norm=reference.cell_norm,
        )
        lightning_module = HeatmapLightningModule(
            model=heatmap_model,
            half_m=reference.half_m,
            learning_rate=TRAINING_DEFAULTS["LEARNING_RATE"] * args.lr_scale,
            weight_decay=TRAINING_DEFAULTS["WEIGHT_DECAY"],
            epochs=args.epochs,
            sigma_m=args.sigma_m,
            offset_weight=args.offset_weight,
        )
        monitor = "val/median_m"
        should_test = True
    else:
        args.train = _resolve_train_cities(args.data, args.train, args.test)
        data = GNSSGraphDataModule(
            data_dir=args.data,
            train_cities=args.train,
            test_cities=args.test,
            stride=args.stride,
            layouts=args.layouts,
            val_layouts=args.val_layouts,
            mode=args.mode,
            anchor=args.anchor,
            relative_rssi=args.relrssi,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        data.setup("fit")
        lightning_module = GNSSLightningModule(
            model=_build_model(args),
            mode=args.mode,
            gaussian=args.gauss,
            augment=args.aug,
            selection=args.select,
            learning_rate=TRAINING_DEFAULTS["LEARNING_RATE"] * args.lr_scale,
            weight_decay=TRAINING_DEFAULTS["WEIGHT_DECAY"],
            epochs=args.epochs,
            test_city_names=data.test_city_names,
        )
        monitor = "val/nll" if args.select == "nll" else "val/mae"
        should_test = bool(data.test_graphs)

    run_dir = Path(args.out).expanduser() / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="best",
        monitor=monitor,
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    logger = False
    if args.wandb:
        from lightning.pytorch.loggers import WandbLogger

        logger = WandbLogger(
            project=os.environ.get("WANDB_PROJECT", "gnss-runs"),
            entity=os.environ.get("WANDB_ENTITY") or None,
            name=args.tag,
            group=args.group or None,
            save_dir=str(run_dir),
            config=vars(args),
        )
    trainer = pl.Trainer(
        accelerator="gpu" if args.device == "cuda" else "cpu",
        devices=1,
        max_epochs=args.epochs,
        callbacks=[checkpoint],
        logger=logger,
        default_root_dir=run_dir,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )
    trainer.fit(lightning_module, datamodule=data)
    if should_test:
        trainer.test(lightning_module, datamodule=data, ckpt_path="best")
    if logger:
        logger.experiment.finish()
    print(f"Best checkpoint: {checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
