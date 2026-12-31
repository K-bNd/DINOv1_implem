"""Pydantic configuration models for DINOv1 architecture, datasets, and training."""

from typing import Literal

from pydantic import BaseModel


class ConfigDINO(BaseModel):
    """Configuration for the DINOv1 model and self-distillation schedules."""

    backbone_model: str = "vit_tiny"
    patch_size: int = 16
    out_dim: int = 192
    reg_tokens: int = 0
    teacher_temp_start: float = 0.04
    teacher_temp_end: float = 0.07
    teacher_temp_epochs: int = 30  # length of cosine schedule for teacher temperature
    student_temp: float = 0.1
    teacher_momentum_start: float = 0.996
    teacher_momentum_end: float = 1
    center_momentum: float = 0.9


class ConfigDINO_Head(BaseModel):
    """Configuration for the DINOv1 MLP projection head."""

    out_dim: int = 1024
    hidden_dim: int = 256
    bottleneck_dim: int = 128
    use_bn: bool = False


class ConfigDataset(BaseModel):
    """Configuration for dataset loading and multi-crop augmentations."""

    name: str = "CIFAR10"
    root: str = "./data"
    img_size: int | None = None
    num_workers: int = 4
    pin_memory: bool | None = None
    num_classes: int = 10
    global_crop_ratio: tuple[float, float] = (0.32, 1.0)
    local_crop_ratio: tuple[float, float] = (0.05, 0.32)
    local_crop_size: int = 8
    nb_local_crops: int = 8
    dataset_means: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    dataset_stds: tuple[float, float, float] = (0.2023, 0.1994, 0.2010)


class ConfigTrain(BaseModel):
    """Configuration for optimization, scheduling, evaluation, and checkpointing."""

    seed: int = 42
    batch_size: int = 128
    optimizer: str = "adamw"
    warmup_epochs: int = 10
    epochs: int = 100
    min_lr: float = 1e-6
    start_lr: float = 5e-5
    weight_decay_start: float = 0.04
    weight_decay_end: float = 0.4
    lr_step_size: int = 10
    lr_cycle_epochs: int = 20
    lr_cycle_mult: int = 1
    eval_freq: int = 10
    eval_type: Literal["knn", "linear", "both"] = "knn"
    eval_knn_k: int = 20
    eval_linear_epochs: int = 20
    lr_scheduler_type: Literal["cosine", "linear", "plateau", "step", "cyclic"] = (
        "cosine"
    )
    checkpoint_path: str = "checkpoints"
    checkpoint_freq: int = 10
