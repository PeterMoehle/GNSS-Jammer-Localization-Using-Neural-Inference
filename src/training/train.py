import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchinfo import summary

from src.data.data_preprocessing import load_heatmap_dataloaders
from src.prototypes.heatmap.model import (
    GNN,
    FlowGNN,
    JammerHeatmapNet,
    TimestepGNN,
    decode_heatmap,
    jammer_loss,
)
from src.prototypes.heatmap.settings import settings
from src.prototypes.heatmap.utils import AverageMeter


def _flow_velocity_loss(model: FlowGNN, batch, generator: torch.Generator | None = None) -> torch.Tensor:
    target_pos = batch.y_pos.float().reshape(-1, model.coord_dim)
    y_1 = model.normalize_pos(target_pos)

    if generator is None:
        y_0 = torch.randn_like(y_1)
        t = torch.rand(y_1.size(0), device=y_1.device, dtype=y_1.dtype)
    else:
        y_0 = torch.randn(y_1.shape, generator=generator, device=y_1.device, dtype=y_1.dtype)
        t = torch.rand((y_1.size(0),), generator=generator, device=y_1.device, dtype=y_1.dtype)

    y_t = (1.0 - t.unsqueeze(-1)) * y_0 + t.unsqueeze(-1) * y_1
    target_v = y_1 - y_0
    pred_v = model(batch, y_t, t)
    return F.mse_loss(pred_v, target_v)


def train_one_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    criterion,
    device,
) -> float | None:
    loss_meter: AverageMeter = AverageMeter()
    num_steps = len(train_loader)
    progress_bar = tqdm(train_loader, total=num_steps, desc="Training", leave=False)

    model.train()

    for num_batches, data in enumerate(progress_bar):
        batch = data.to(device)

        optimizer.zero_grad()
        if isinstance(model, GNN):
            gnn_prediction, final_prediction, weight = model(batch)
            loss_gnn = criterion(gnn_prediction, batch.y_pos)
            loss_final = criterion(final_prediction, batch.y_pos)
            loss = (loss_gnn + loss_final) / 2
        elif isinstance(model, TimestepGNN):
            pred, _ = model(batch)
            target_xyz = batch.y_pos.float().reshape(batch.num_graphs, -1, 3)
            loss = criterion(pred, target_xyz)
        elif isinstance(model, FlowGNN):
            loss = _flow_velocity_loss(model, batch)
        else:
            raise TypeError(f"Unsupported model type: {type(model).__name__}")

        loss.backward()
        optimizer.step()
        scheduler.step()

        loss_meter.update(loss.detach().item(), batch.num_graphs)

    return loss_meter.avg


def validate_one_epoch(
    model,
    val_loader,
    criterion,
    device,
) -> float:
    loss_meter: AverageMeter = AverageMeter()
    num_steps = len(val_loader)
    progress_bar = tqdm(val_loader, total=num_steps, desc="Validation", leave=False)

    model.eval()
    val_gen = torch.Generator(device=device).manual_seed(42)

    with torch.no_grad():
        for num_batches, data in enumerate(progress_bar):
            batch = data.to(device)

            if isinstance(model, GNN):
                gnn_prediction, final_prediction, weight = model(batch)
                loss_gnn = criterion(gnn_prediction, batch.y_pos)
                loss_final = criterion(final_prediction, batch.y_pos)
                loss = (loss_gnn + loss_final) / 2
            elif isinstance(model, TimestepGNN):
                pred, _ = model(batch)
                target_xyz = batch.y_pos.float().reshape(batch.num_graphs, -1, 3)
                loss = criterion(pred, target_xyz)
            elif isinstance(model, FlowGNN):
                loss = _flow_velocity_loss(model, batch, generator=val_gen)
            else:
                raise TypeError(f"Unsupported model type: {type(model).__name__}")

            loss_meter.update(loss.detach().item(), batch.num_graphs)

    return loss_meter.avg


@torch.no_grad()
def evaluate_flow_positions(model: FlowGNN, loader, device, integration_steps=32, seed=1234):
    """Integrate the learned flow from fixed Gaussian seeds and score XY error in metres."""
    if integration_steps < 1:
        raise ValueError("integration_steps must be at least one")

    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    errors = []
    wcl_errors = []

    for data in loader:
        batch = data.to(device)
        batch_size = batch.num_graphs
        position = torch.randn(
            (batch_size, model.coord_dim),
            generator=generator,
            device=device,
            dtype=batch.y_pos.dtype,
        )
        dt = 1.0 / integration_steps
        for step in range(integration_steps):
            time = torch.full(
                (batch_size,), step * dt, device=device, dtype=position.dtype
            )
            position = position + dt * model(batch, position, time)

        prediction = model.denormalize_pos(position)
        target = batch.y_pos.float().reshape(batch_size, -1, model.coord_dim)[:, 0]
        errors.append(torch.linalg.vector_norm(prediction[:, :2] - target[:, :2], dim=-1))

        if getattr(batch, "wcl_pos", None) is not None:
            wcl = batch.wcl_pos.float().reshape(batch_size, -1, 3)[:, 0, :2]
            wcl_errors.append(torch.linalg.vector_norm(wcl - target[:, :2], dim=-1))

    error_m = torch.cat(errors).cpu().numpy()
    metrics = {
        "mean_m": float(error_m.mean()),
        "median_m": float(np.median(error_m)),
        "p90_m": float(np.percentile(error_m, 90)),
    }
    if wcl_errors:
        wcl_error_m = torch.cat(wcl_errors).cpu().numpy()
        metrics.update(
            wcl_mean_m=float(wcl_error_m.mean()),
            wcl_median_m=float(np.median(wcl_error_m)),
            wcl_p90_m=float(np.percentile(wcl_error_m, 90)),
        )
    return metrics


def _heatmap_batch_to_device(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _resolve_heatmap_precision(device, precision):
    if precision not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError(f"Unsupported heatmap precision: {precision}")
    if precision == "fp32" or device.type != "cuda":
        if precision != "auto" and precision != "fp32" and device.type != "cuda":
            raise RuntimeError(f"HEATMAP_PRECISION={precision} requires CUDA")
        return None, False, "fp32"
    if precision == "auto":
        precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 was requested, but this CUDA device does not support it")
        return torch.bfloat16, False, "bf16"
    if precision == "fp16":
        return torch.float16, True, "fp16"
    return None, False, "fp32"


def train_heatmap_one_epoch(model, loader, optimizer, scheduler, device,
                            sigma_norm, offset_weight=2.0, amp_dtype=None,
                            scaler=None):
    model.train()
    total_loss, total_samples = 0.0, 0
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=False)
    progress = tqdm(loader, total=len(loader), desc="Heatmap training", leave=False)
    for batch in progress:
        batch = _heatmap_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ):
            output = model(
                batch["sensor_feats"], batch["sensor_valid"], batch["map"]
            )
        loss, _ = jammer_loss(
            output, batch["target_xy"], model, sigma_norm, offset_weight
        )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled() or scaler.get_scale() >= previous_scale:
            scheduler.step()

        batch_size = batch["target_xy"].shape[0]
        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_heatmap(model, loader, device, amp_dtype=None):
    model.eval()
    errors_m, wcl_errors_m = [], []
    progress = tqdm(loader, total=len(loader), desc="Heatmap evaluation", leave=False)
    for batch in progress:
        batch = _heatmap_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ):
            output = model(
                batch["sensor_feats"], batch["sensor_valid"], batch["map"]
            )
        decoded = decode_heatmap(output, model)
        scale_m = batch["half_m"]
        errors_m.append(
            (decoded["pos"] - batch["target_xy"]).norm(dim=-1) * scale_m
        )
        wcl_errors_m.append(
            (batch["wcl_xy"] - batch["target_xy"]).norm(dim=-1) * scale_m
        )

    errors = torch.cat(errors_m).cpu().numpy()
    wcl_errors = torch.cat(wcl_errors_m).cpu().numpy()
    return {
        "mean_m": float(errors.mean()),
        "median_m": float(np.median(errors)),
        "p90_m": float(np.percentile(errors, 90)),
        "wcl_mean_m": float(wcl_errors.mean()),
        "wcl_median_m": float(np.median(wcl_errors)),
        "wcl_p90_m": float(np.percentile(wcl_errors, 90)),
    }


def run_heatmap_training(train_files, test_files, output_dir, run=None, logger=None,
                         epochs=None, batch_size=None, eval_batch_size=None,
                         learning_rate=None, weight_decay=None, workers=4,
                         sigma_m=15.0, offset_weight=2.0, precision=None,
                         ood_test_files=None):
    """Train the heatmap family using v1-matched episode splits and snapshots."""
    logger = logger or logging.getLogger(__name__)
    epochs = settings.NUM_EPOCHS if epochs is None else epochs
    batch_size = settings.HEATMAP_BATCH_SIZE if batch_size is None else batch_size
    eval_batch_size = settings.HEATMAP_BATCH_SIZE if eval_batch_size is None else eval_batch_size
    learning_rate = settings.LEARNING_RATE if learning_rate is None else learning_rate
    weight_decay = settings.WEIGHT_DECAY if weight_decay is None else weight_decay
    precision = settings.HEATMAP_PRECISION if precision is None else precision
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_id_loader, test_ood_loader, reference = load_heatmap_dataloaders(
        train_files,
        test_files,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        workers=workers,
        check=True,
        ood_test_files=ood_test_files,
    )
    if not len(train_loader):
        raise ValueError("Heatmap training loader is empty")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_grad_scaler, precision_name = _resolve_heatmap_precision(
        device, precision
    )
    logger.info("Heatmap precision: %s", precision_name)
    model = JammerHeatmapNet(
        grid_hw=reference.grid_hw,
        cell_norm=reference.cell_norm,
    ).to(device)
    summary_batch = next(iter(train_loader))
    summary_inputs = tuple(
        summary_batch[key][:1].to(device)
        for key in ("sensor_feats", "sensor_valid", "map")
    )
    logger.info(
        "Heatmap model summary:\n%s",
        summary(model, input_data=summary_inputs, verbose=0, device=device.type),
    )
    sigma_norm = sigma_m / reference.half_m
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        total_steps=epochs * len(train_loader),
        pct_start=0.2,
        anneal_strategy="linear",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_median = float("inf")
    best_path = output_dir / "best_model.pth"
    for epoch in range(1, epochs + 1):
        objective = train_heatmap_one_epoch(
            model, train_loader, optimizer, scheduler, device, sigma_norm,
            offset_weight=offset_weight, amp_dtype=amp_dtype, scaler=scaler,
        )
        val_metrics = evaluate_heatmap(model, val_loader, device, amp_dtype)
        logger.info(
            "Epoch %d | heatmap objective %.5f | val XY median %.3f m | "
            "mean %.3f m | p90 %.3f m",
            epoch, objective, val_metrics["median_m"], val_metrics["mean_m"],
            val_metrics["p90_m"],
        )
        if run is not None:
            run.log({
                "epoch": epoch,
                "heatmap_train_objective": objective,
                **{f"val_{key}": value for key, value in val_metrics.items()},
            })

        if val_metrics["median_m"] < best_median:
            best_median = val_metrics["median_m"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_median_m": best_median,
                "grid_hw": reference.grid_hw,
                "cell_norm": reference.cell_norm,
                "half_m": reference.half_m,
            }, best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_id_metrics = evaluate_heatmap(model, test_id_loader, device, amp_dtype)
    logger.info(
        "ID test | XY median %.3f m | mean %.3f m | p90 %.3f m | WCL median %.3f m",
        test_id_metrics["median_m"], test_id_metrics["mean_m"], test_id_metrics["p90_m"],
        test_id_metrics["wcl_median_m"],
    )
    test_ood_metrics = None
    if test_ood_loader is not None:
        test_ood_metrics = evaluate_heatmap(model, test_ood_loader, device, amp_dtype)
        logger.info(
            "OOD test | XY median %.3f m | mean %.3f m | p90 %.3f m | WCL median %.3f m",
            test_ood_metrics["median_m"], test_ood_metrics["mean_m"],
            test_ood_metrics["p90_m"], test_ood_metrics["wcl_median_m"],
        )
    torch.save(model.state_dict(), output_dir / "final_model.pth")
    if run is not None:
        run.log({f"test_id_{key}": value for key, value in test_id_metrics.items()})
        if test_ood_metrics is not None:
            run.log({f"test_ood_{key}": value for key, value in test_ood_metrics.items()})
        run.log({"best_model_path": str(best_path)})
    return {
        "best_val_median_m": best_median,
        "test_id": test_id_metrics,
        "test_ood": test_ood_metrics,
        "test": test_id_metrics,
    }