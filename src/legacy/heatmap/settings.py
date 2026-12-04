"""
Makes sure all the settings are loaded and exist. to override values, please make your own config.env file
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.main import SettingsConfigDict


class TrainingSettings(BaseSettings):
    MODEL_FAMILY: Literal["GNN", "HEATMAP"] = "HEATMAP"
    BATCH_SIZE: int = 128
    HEATMAP_BATCH_SIZE: int = 16
    HEATMAP_PRECISION: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    LEARNING_RATE: float = 0.0006703373871168542
    WEIGHT_DECAY: float = 0.00001
    NUM_EPOCHS: int = 10
    VAL_DISCRITE_COEFF: float = 0.1
    TEST_DISCRITE_COEFF: float = 0.1
    RUN_PATH: str = "runs"
    CONTINUE_TRAINING: bool = False
    CHECKPOINT_PATH: str = ""
    PATIENCE: int = 10

class ModelArchitectureSettings(BaseSettings):
    MODEL_TYPE: str = "GAT"
    IN_CHANNELS: int = 5
    OUT_CHANNELS: int = 128
    HIDDEN_CHANNELS: int = 128
    NUM_LAYERS: int = 4
    NUM_HEADS: int = 4
    OUT_FEATURES: int = 3
    DROPOUT_RATE: float = 0.3

class ValTestSettings(BaseSettings):
    TEST_BATCH_SIZE: int = 8
    RESUME: bool = False
    INFERENCE: bool = False 

class WandBSettings(BaseSettings):
    WANDB_ENTITY: str = "lorenzpfei-thws-w-rzburg"
    WANDB_PROJECT: str = "GNSS"

class Settings(
    TrainingSettings,
    ModelArchitectureSettings,
    ValTestSettings,
    WandBSettings
):
    model_config = SettingsConfigDict(env_file="config.env")

    def to_wandb_config(self) -> dict[str, int | float | str]:
        return self.model_dump(
            include={
                "BATCH_SIZE",
                "HEATMAP_BATCH_SIZE",
                "HEATMAP_PRECISION",
                "MODEL_FAMILY",
                "LEARNING_RATE",
                "WEIGHT_DECAY",
                "NUM_EPOCHS",
                "VAL_DISCRITE_COEFF",
                "TEST_DISCRITE_COEFF",
                "PATIENCE",
                "MODEL_TYPE",
                "IN_CHANNELS",
                "OUT_CHANNELS",
                "HIDDEN_CHANNELS",
                "NUM_LAYERS",
                "NUM_HEADS",
                "OUT_FEATURES",
                "DROPOUT_RATE",
            }
        )
    


settings: Settings = Settings()