"""Run the configured FlowGNN or heatmap localization training pipeline."""

import logging
import random
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import OneCycleLR

import wandb
from torchinfo import summary
from src.data.data_preprocessing import load_dataloader_v1
from src.prototypes.heatmap.model import FlowGNN
from src.prototypes.heatmap.settings import settings
from src.training.train import (
    evaluate_flow_positions,
    run_heatmap_training,
    train_one_epoch,
    validate_one_epoch,
)
from src.prototypes.heatmap.utils import (
    checkpoint_model,
    configure_logging,
    load_checkpoint,
    set_training_folder,
)

TRAIN_FILES: list[str | Path] = [
    "new_model_architecture/data/multi_scene_ds/munich_train.h5",
    "new_model_architecture/data/multi_scene_ds/florence_train.h5",
    "new_model_architecture/data/multi_scene_ds/san_francisco_train.h5",
]
TEST_FILES: list[str | Path] = ["new_model_architecture/data/multi_scene_ds/etoile_test.h5"]
HEATMAP_TRAIN_FILES: list[str | Path] = [
    "new_model_architecture/data/multi_scene_ds/munich_train.h5",
    "new_model_architecture/data/multi_scene_ds/florence_train.h5",
    "new_model_architecture/data/multi_scene_ds/san_francisco_train.h5",
]
HEATMAP_TEST_ID_FILES: list[str | Path] = HEATMAP_TRAIN_FILES
HEATMAP_TEST_OOD_FILES: list[str | Path] = [
    "new_model_architecture/data/multi_scene_ds/etoile_test.h5",
]


class _FlowSummaryWrapper(nn.Module):
    def __init__(self, model, batch):
        super().__init__()
        self.model = model
        self.batch = batch

    def forward(self, position, flow_time):
        return self.model(self.batch, position, flow_time)


def _run_gnn(training_folder, logger, run, device):
    train_loader, val_loader, test_loader = load_dataloader_v1(
        train_dataset_filepaths=TRAIN_FILES,
        test_dataset_filepaths=TEST_FILES,
    )
    logger.info(
        "Batches | train %d | validation %d | test %d",
        len(train_loader), len(val_loader), len(test_loader),
    )

    model = FlowGNN().to(device)
    summary_batch = next(iter(train_loader)).to(device)
    flow_state = torch.zeros(
        summary_batch.num_graphs, model.coord_dim, device=device
    )
    flow_time = torch.zeros(summary_batch.num_graphs, device=device)
    logger.info(
        "FlowGNN model summary:\n%s",
        summary(
            _FlowSummaryWrapper(model, summary_batch),
            input_data=(flow_state, flow_time),
            verbose=0,
            device=device.type,
        ),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.LEARNING_RATE,
        weight_decay=settings.WEIGHT_DECAY,
    )
    criterion = nn.MSELoss()
    scheduler = OneCycleLR(
        optimizer,
        max_lr=settings.LEARNING_RATE,
        epochs=settings.NUM_EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
        anneal_strategy="linear",
    )

    best_val_median_m = float("inf")
    start_epoch = 0
    patience_counter = 0
    if settings.CONTINUE_TRAINING:
        if not settings.CHECKPOINT_PATH:
            raise ValueError("CHECKPOINT_PATH is required when CONTINUE_TRAINING is enabled")
        checkpoint_path = Path(settings.CHECKPOINT_PATH)
        if checkpoint_path.exists():
            checkpoint, model, optimizer, scheduler, start_epoch, best_val_median_m = load_checkpoint(
                checkpoint_path, model, optimizer, scheduler, device
            )
            random.setstate(checkpoint["python_random_state"])
            torch.random.set_rng_state(checkpoint["torch_random_state"])
            if torch.cuda.is_available() and checkpoint["cuda_random_state"] is not None:
                torch.cuda.set_rng_state_all(checkpoint["cuda_random_state"])
            if checkpoint["dataset_filepaths"] != TRAIN_FILES:
                raise ValueError("Training dataset differs from checkpoint dataset")

    best_path = training_folder / "best_model.pth"
    for epoch in range(start_epoch, settings.NUM_EPOCHS):
        train_objective = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        val_objective = validate_one_epoch(model, val_loader, criterion, device)
        val_metrics = evaluate_flow_positions(model, val_loader, device)
        logger.info(
            "Epoch %d | train flow objective %.6f | val flow objective %.6f | "
            "val XY median %.3f m | mean %.3f m | p90 %.3f m",
            epoch, train_objective, val_objective, val_metrics["median_m"],
            val_metrics["mean_m"], val_metrics["p90_m"],
        )
        run.log({
            "epoch": epoch,
            "train_flow_objective": train_objective,
            "val_flow_objective": val_objective,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        })

        if val_metrics["median_m"] < best_val_median_m:
            best_val_median_m = val_metrics["median_m"]
            patience_counter = 0
            checkpoint_model(
                model, optimizer, scheduler, epoch, best_val_median_m,
                TRAIN_FILES, best_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= settings.PATIENCE:
                logger.info("Early stopping after %d epochs without median-error improvement", settings.PATIENCE)
                break

    if best_path.exists():
        checkpoint, model, optimizer, scheduler, _, _ = load_checkpoint(
            best_path, model, optimizer, scheduler, device
        )
    test_metrics = evaluate_flow_positions(model, test_loader, device)
    logger.info(
        "Test | XY median %.3f m | mean %.3f m | p90 %.3f m",
        test_metrics["median_m"], test_metrics["mean_m"], test_metrics["p90_m"],
    )
    torch.save(model.state_dict(), training_folder / "final_model.pth")
    run.log({f"test_{key}": value for key, value in test_metrics.items()})
    return test_metrics


def main():
    training_folder = set_training_folder(Path(settings.RUN_PATH))
    configure_logging(log_file_path=training_folder / "training.log")
    logger = logging.getLogger(__name__)
    run = wandb.init(
        entity=settings.WANDB_ENTITY,
        project=settings.WANDB_PROJECT,
        config=settings.to_wandb_config(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Selected model family: %s | device: %s", settings.MODEL_FAMILY, device)

    if settings.MODEL_FAMILY == "HEATMAP":
        result = run_heatmap_training(
            HEATMAP_TRAIN_FILES,
            HEATMAP_TEST_ID_FILES,
            training_folder,
            run=run,
            logger=logger,
            ood_test_files=HEATMAP_TEST_OOD_FILES,
        )
        run.finish()
        return result
    elif settings.MODEL_FAMILY == "GNN":
        result = _run_gnn(training_folder, logger, run, device)
        run.finish()
        return result

if __name__ == "__main__":
    main()