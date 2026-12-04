import lightning.pytorch as pl

from src.data.data_preprocessing import load_heatmap_dataloaders


class HeatmapDataModule(pl.LightningDataModule):
    def __init__(self, train_files, test_files, ood_test_files=(), batch_size=16,
                 workers=4):
        super().__init__()
        self.train_files = list(train_files)
        self.test_files = list(test_files)
        self.ood_test_files = list(ood_test_files)
        self.batch_size = batch_size
        self.workers = workers
        self.train_loader = None
        self.val_loader = None
        self.test_id_loader = None
        self.test_ood_loader = None
        self.reference = None

    def setup(self, stage=None):
        if self.train_loader is not None:
            return
        (self.train_loader, self.val_loader, self.test_id_loader,
         self.test_ood_loader, self.reference) = load_heatmap_dataloaders(
            self.train_files,
            self.test_files,
            batch_size=self.batch_size,
            eval_batch_size=self.batch_size,
            workers=self.workers,
            check=True,
            ood_test_files=self.ood_test_files,
        )

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        if self.test_ood_loader is None:
            return self.test_id_loader
        return [self.test_id_loader, self.test_ood_loader]