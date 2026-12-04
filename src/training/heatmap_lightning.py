import lightning.pytorch as pl
import torch
from torch.optim.lr_scheduler import OneCycleLR

from src.prototypes.heatmap.model import decode_heatmap, jammer_loss


class HeatmapLightningModule(pl.LightningModule):
    def __init__(self, model, half_m, learning_rate, weight_decay, epochs,
                 sigma_m=15.0, offset_weight=2.0):
        super().__init__()
        self.model = model
        self.sigma_norm = sigma_m / half_m
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.offset_weight = offset_weight
        self.validation_errors = []
        self.validation_wcl_errors = []
        self.test_errors = {}
        self.test_wcl_errors = {}
        self.save_hyperparameters(ignore=["model"])

    def forward(self, batch):
        return self.model(batch["sensor_feats"], batch["sensor_valid"], batch["map"])

    def training_step(self, batch, batch_idx):
        output = self(batch)
        loss, _ = jammer_loss(
            output, batch["target_xy"], self.model, self.sigma_norm,
            self.offset_weight,
        )
        self.log("train/loss", loss, on_step=True, on_epoch=True,
                 batch_size=batch["target_xy"].shape[0], prog_bar=True)
        return loss

    def _errors(self, batch):
        decoded = decode_heatmap(self(batch), self.model)
        scale = batch["half_m"]
        prediction_error = (decoded["pos"] - batch["target_xy"]).norm(dim=-1) * scale
        wcl_error = (batch["wcl_xy"] - batch["target_xy"]).norm(dim=-1) * scale
        return prediction_error, wcl_error

    def on_validation_epoch_start(self):
        self.validation_errors.clear()
        self.validation_wcl_errors.clear()

    def validation_step(self, batch, batch_idx):
        prediction_error, wcl_error = self._errors(batch)
        self.validation_errors.append(prediction_error.detach())
        self.validation_wcl_errors.append(wcl_error.detach())

    def on_validation_epoch_end(self):
        errors = torch.cat(self.validation_errors)
        wcl_errors = torch.cat(self.validation_wcl_errors)
        self.log("val/median_m", errors.median(), prog_bar=True, sync_dist=True)
        self.log("val/mean_m", errors.mean(), sync_dist=True)
        self.log("val/p90_m", torch.quantile(errors, 0.9), sync_dist=True)
        self.log("val/wcl_median_m", wcl_errors.median(), sync_dist=True)

    def on_test_epoch_start(self):
        self.test_errors.clear()
        self.test_wcl_errors.clear()

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        prediction_error, wcl_error = self._errors(batch)
        self.test_errors.setdefault(dataloader_idx, []).append(prediction_error.detach())
        self.test_wcl_errors.setdefault(dataloader_idx, []).append(wcl_error.detach())

    def on_test_epoch_end(self):
        for loader_index, chunks in self.test_errors.items():
            errors = torch.cat(chunks)
            wcl_errors = torch.cat(self.test_wcl_errors[loader_index])
            prefix = "test_id" if loader_index == 0 else "test_ood"
            self.log(f"{prefix}/median_m", errors.median(), sync_dist=True)
            self.log(f"{prefix}/mean_m", errors.mean(), sync_dist=True)
            self.log(f"{prefix}/p90_m", torch.quantile(errors, 0.9), sync_dist=True)
            self.log(f"{prefix}/wcl_median_m", wcl_errors.median(), sync_dist=True)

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