import math

import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import OneCycleLR

from src.data.gnss_runs import SCALE, augment_batch

K68 = -2 * math.log(0.32)
FLOW_SAMPLES = 64


def _loss(model, batch, gaussian):
    gnn_prediction, final_prediction, _ = model(batch)
    if getattr(model, "flow", None) is not None:
        distribution_loss = model.flow.loss(batch.y_pos[:, :2], model.graph_representation)
        return (F.mse_loss(gnn_prediction, batch.y_pos) + distribution_loss) / 2
    if not gaussian:
        return (F.mse_loss(gnn_prediction, batch.y_pos) + F.mse_loss(final_prediction, batch.y_pos)) / 2
    sigma = model.sigma(batch)[:, 0]
    squared_error = ((final_prediction[:, :2] - batch.y_pos[:, :2]) ** 2).sum(1)
    return (F.mse_loss(gnn_prediction, batch.y_pos)
            + (2 * torch.log(sigma) + squared_error / (2 * sigma**2)).mean()) / 2


class GNSSLightningModule(pl.LightningModule):
    def __init__(self, model, mode, gaussian, augment, selection, learning_rate,
                 weight_decay, epochs, test_city_names=()):
        super().__init__()
        self.model = model
        self.mode = mode
        self.gaussian = gaussian
        self.use_augmentation = augment
        self.selection = selection
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.test_city_names = list(test_city_names)
        self.save_hyperparameters(ignore=["model"])

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        if self.use_augmentation:
            batch = augment_batch(batch, self.mode == "map")
        loss = _loss(self.model, batch, self.gaussian)
        self.log("train/loss", loss, on_step=True, on_epoch=True,
                 batch_size=batch.num_graphs, prog_bar=True)
        return loss

    def _metrics(self, batch):
        gnn_prediction, prediction, weight = self.model(batch)
        flow = getattr(self.model, "flow", None)
        if flow is not None:
            samples, _ = flow.sample(self.model.graph_representation, FLOW_SAMPLES)
            log_prob = flow.log_prob(batch.y_pos[:, :2], self.model.graph_representation)
            prediction = torch.cat([samples.mean(1), torch.zeros_like(samples[:, 0, :1])], 1)
            nll = 2 * math.log(SCALE) - log_prob
        else:
            nll = None

        if self.mode == "asis":
            position_m = prediction[:, :2]
        else:
            position_m = batch.anchor_abs[:, :2] + SCALE * prediction[:, :2]
        target_m = batch.jam_abs[:, :2]
        error_m = torch.linalg.vector_norm(position_m - target_m, dim=1)
        metrics = {"mae": error_m.mean(), "gnn_mae": (
            torch.linalg.vector_norm(
                (gnn_prediction[:, :2] if self.mode == "asis" else
                 batch.anchor_abs[:, :2] + SCALE * gnn_prediction[:, :2]) - target_m,
                dim=1,
            ).mean()
        ), "blend_weight": weight.mean()}

        if self.gaussian:
            sigma = self.model.sigma(batch)[:, 0]
            scale = SCALE if self.mode != "asis" else 1.0
            sigma_m = sigma * scale
            metrics["nll"] = (2 * torch.log(sigma_m) + error_m**2 / (2 * sigma_m**2)).mean()
            metrics["in68"] = (error_m**2 <= K68 * sigma_m**2).float().mean()
        elif nll is not None:
            metrics["nll"] = nll.mean()
        return metrics

    def validation_step(self, batch, batch_idx):
        metrics = self._metrics(batch)
        self.log("val/mae", metrics["mae"], on_step=False, on_epoch=True,
                 batch_size=batch.num_graphs, prog_bar=True, sync_dist=True)
        self.log("val/gnn_mae", metrics["gnn_mae"], on_step=False, on_epoch=True,
                 batch_size=batch.num_graphs, sync_dist=True)
        self.log("val/blend_weight", metrics["blend_weight"], on_step=False,
                 on_epoch=True, batch_size=batch.num_graphs, sync_dist=True)
        if "nll" in metrics:
            self.log("val/nll", metrics["nll"], on_step=False, on_epoch=True,
                     batch_size=batch.num_graphs, prog_bar=self.selection == "nll",
                     sync_dist=True)
        if "in68" in metrics:
            self.log("val/in68", metrics["in68"], on_step=False, on_epoch=True,
                     batch_size=batch.num_graphs, sync_dist=True)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        metrics = self._metrics(batch)
        city = (self.test_city_names[dataloader_idx]
                if dataloader_idx < len(self.test_city_names) else str(dataloader_idx))
        for name, value in metrics.items():
            self.log(f"test/{city}/{name}", value, on_step=False, on_epoch=True,
                     batch_size=batch.num_graphs, sync_dist=True,
                     add_dataloader_idx=False)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = OneCycleLR(
            optimizer,
            max_lr=self.learning_rate,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.2,
            anneal_strategy="linear",
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }