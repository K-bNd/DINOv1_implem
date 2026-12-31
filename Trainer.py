"""Training loop and checkpoint management for DINOv1."""

import logging
import os
import warnings

import torch
import wandb
from torch.optim import Optimizer
from tqdm import tqdm

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)
from eval import Evaluator
from models.DINO import DINO
from models.DINO_loss import DINO_Loss
from utils import DataTransformDINO, cosine_scheduler, init_dataloader


class Trainer:
    """Manages DINOv1 training, optimization, scheduling, evaluation, and checkpointing."""

    def __init__(
        self,
        run_id: str,
        dino_config: ConfigDINO,
        dino_head_config: ConfigDINO_Head,
        dataset_config: ConfigDataset,
        train_config: ConfigTrain,
        device: str = "cuda",
    ) -> None:
        """Initialize the Trainer with model, optimizer, dataloader, scheduler, and loss.

        Args:
            run_id (str): Unique identifier for the training run (e.g., WandB run ID).
            dino_config (ConfigDINO): DINO model and distillation schedule configuration.
            dino_head_config (ConfigDINO_Head): Projection head configuration.
            dataset_config (ConfigDataset): Dataset and augmentation configuration.
            train_config (ConfigTrain): Optimization, evaluation, and checkpoint configuration.
            device (str, optional): Target device (`"cuda"` or `"cpu"`). Defaults to `"cuda"`.
        """
        self.run_id = run_id
        self.device = device
        self.dino_config = dino_config
        self.dino_head_config = dino_head_config
        self.dataset_config = dataset_config
        self.train_config = train_config
        self.checkpoint_path = train_config.checkpoint_path
        self.checkpoint_freq = train_config.checkpoint_freq

        os.makedirs(self.checkpoint_path, exist_ok=True)

        self.model = DINO(
            dino_config, dino_head_config, dataset_config, train_config
        ).to(self.device)
        wandb.watch(self.model)

        self.optimizer = self._init_optimizer(train_config.optimizer)
        self.dataloader, _ = init_dataloader(
            self.dataset_config.name,
            self.dataset_config.root,
            self.train_config.batch_size,
            self.device,
            transforms=DataTransformDINO(dataset_config, dino_config),
            num_workers=self.dataset_config.num_workers,
            pin_memory=self.dataset_config.pin_memory,
        )

        self.scheduler = self._set_scheduler(
            self.train_config.lr_scheduler_type,
            len(self.dataloader),  # type: ignore
        )

        self.loss_fn = DINO_Loss(
            dino_config, train_config, dino_head_config.out_dim
        ).to(device)
        self.amp_enabled = self.device != "cpu"
        self.training_dtype = torch.float16 if self.amp_enabled else torch.bfloat16
        self.scaler = torch.amp.GradScaler(self.device, enabled=self.amp_enabled)
        self._evaluator: Evaluator | None = None
        self.last_eval_metrics: dict[str, float] = {}

    def _init_optimizer(self, optimizer_type: str) -> Optimizer:
        """Initialize the optimizer for training.

        Args:
            optimizer_type (str): Optimizer name (`"adamw"`, `"adam"`, or `"sgd"`).

        Returns:
            Optimizer: Configured PyTorch optimizer instance.
        """
        match optimizer_type:
            case "adamw":
                return torch.optim.AdamW(
                    self.model.parameters(),
                    lr=self.train_config.start_lr,
                    weight_decay=self.train_config.weight_decay_start,
                )
            case "adam":
                return torch.optim.Adam(
                    self.model.parameters(),
                    lr=self.train_config.start_lr,
                    weight_decay=self.train_config.weight_decay_start,
                )
            case "sgd":
                return torch.optim.SGD(
                    self.model.parameters(),
                    lr=self.train_config.start_lr,
                    weight_decay=self.train_config.weight_decay_start,
                )
            case _:
                logging.error(f"Unsupported optimizer: {optimizer_type}")
                raise ValueError(f"Unsupported optimizer: {optimizer_type}")

    def _set_scheduler(
        self, scheduler_type: str, nb_iters: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        main_iters = max(
            1, (self.train_config.epochs - self.train_config.warmup_epochs) * nb_iters
        )
        match scheduler_type:
            case "cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=main_iters,
                    eta_min=self.train_config.min_lr,
                )
            case "linear":
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    self.optimizer,
                    start_factor=1.0,
                    end_factor=self.train_config.batch_size / 256,
                    total_iters=main_iters,
                )
            case "plateau":
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer,
                    mode="min",
                    factor=0.1,
                    patience=5 * nb_iters,
                    min_lr=self.train_config.min_lr,
                )
                return scheduler
            case "step":
                scheduler = torch.optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=self.train_config.lr_step_size * nb_iters,
                )
            case "cyclic":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    self.optimizer,
                    T_0=max(1, self.train_config.lr_cycle_epochs) * nb_iters,
                    T_mult=max(1, self.train_config.lr_cycle_mult),
                    eta_min=self.train_config.min_lr,
                )
            case _:
                logging.error(f"Unsupported scheduler: {scheduler_type}")
                raise ValueError(f"Unsupported scheduler: {scheduler_type}")
        if self.train_config.warmup_epochs <= 0:
            return scheduler
        warmup_iters = self.train_config.warmup_epochs * nb_iters
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            total_iters=warmup_iters,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, scheduler],
            milestones=[warmup_iters],
        )

    def train_one_epoch(self, epoch: int, loop: tqdm, warmup: bool = False) -> None:
        """Train the model for a single epoch.

        Args:
            epoch (int): Zero-based current epoch index.
            loop (tqdm): Progress bar iterator yielding `(iteration, (crops, labels))`.
            warmup (bool, optional): Whether the current epoch is part of warmup. Defaults to False.
        """
        self.loss_fn.update_teacher_temp(epoch)
        for it, (crops, _) in loop:
            crops = [crop.to(self.device) for crop in crops]
            self.optimizer.zero_grad()
            with torch.autocast(
                device_type=self.device,
                dtype=self.training_dtype,
                enabled=self.amp_enabled,
            ):
                student_out, teacher_out = self.model(crops, training=True)
                loss = self.loss_fn(student_out, teacher_out)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.model.update_teacher(
                epoch * loop.total + it, loop.total * self.train_config.epochs
            )
            self.optimizer.param_groups[0]["weight_decay"] = cosine_scheduler(
                epoch * loop.total + it,
                loop.total * self.train_config.epochs,
                self.train_config.weight_decay_start,
                self.train_config.weight_decay_end,
            )
            wandb.log(
                {
                    "loss": loss.item(),
                    "kl_div": self.loss_fn.last_kl_div,
                    "weight_decay": self.optimizer.param_groups[0]["weight_decay"],
                    "teacher_temp": float(self.loss_fn.teacher_temp),
                    "lr": self.scheduler.get_last_lr()[0]
                    if self.train_config.lr_scheduler_type != "plateau"
                    else next(group["lr"] for group in self.optimizer.param_groups),
                }
            )

            if self.train_config.lr_scheduler_type != "plateau":
                self.scheduler.step()
            else:
                self.scheduler.step(loss.item())

            if warmup:
                loop.set_description(
                    f"(Warmup) Epoch [{epoch + 1} / {self.train_config.warmup_epochs}]"
                )
            else:
                loop.set_description(
                    f"Epoch [{epoch + 1} / {self.train_config.epochs}]"
                )
            loop.set_postfix(
                {
                    "Loss": loss.item(),
                }
            )

    def evaluate(self, epoch: int) -> dict[str, float]:
        """Run periodic evaluation on the student backbone and log metrics to W&B.

        Args:
            epoch (int): Zero-based current epoch index.

        Returns:
            dict[str, float]: Dictionary of logged evaluation metrics (empty if skipped).
        """
        if self._evaluator is None:
            self._evaluator = Evaluator(
                self.model,
                device=self.device,
                show_progress=False,
            )
        if self._evaluator.test_dataloader is None:
            warnings.warn(
                f"Skipping evaluation for dataset '{self.dataset_config.name}': no test/validation split available."
            )
            return {}

        result = self._evaluator.eval(self.train_config.eval_type)
        if isinstance(result, dict):
            metrics = {f"eval/{k}_acc": v for k, v in result.items()}
        else:
            metrics = {f"eval/{self.train_config.eval_type}_acc": float(result)}
        self.last_eval_metrics = dict(metrics)
        wandb.log({"eval/epoch": epoch + 1, **metrics})
        return metrics

    def train(self, warmup: bool = True, start_epoch: int = 0) -> None:
        """Train the model using the configured optimizer and learning rate scheduler.

        Args:
            warmup (bool, optional): Whether to treat the initial `warmup_epochs` epochs
                as warmup. Defaults to True.
            start_epoch (int, optional): Zero-based epoch index to start or resume from.
                Defaults to 0.
        """
        self.model.train()
        for epoch in range(start_epoch, self.train_config.epochs):
            is_warmup = warmup and epoch < self.train_config.warmup_epochs
            loop = tqdm(
                enumerate(self.dataloader),  # type: ignore
                desc="Warmup training" if is_warmup else "Training",
                total=len(self.dataloader),  # type: ignore
                ascii=is_warmup,
            )
            self.train_one_epoch(epoch, loop, warmup=is_warmup)

            if (
                self.train_config.eval_freq > 0
                and (epoch + 1) % self.train_config.eval_freq == 0
            ):
                self.evaluate(epoch)

            if epoch % self.checkpoint_freq == 0:
                self.save_checkpoint(epoch)

    def save_checkpoint(self, epoch: int) -> None:
        """Save the current trainer state and model weights to disk.

        Args:
            epoch (int): Zero-based epoch index recorded in the checkpoint.
        """
        state_dict = {
            "run_id": self.run_id,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "training_dtype": self.training_dtype,
            "amp_enabled": self.amp_enabled,
            "epoch": epoch,
            "dataset_config": self.dataset_config.model_dump(),
            "dino_config": self.dino_config.model_dump(),
            "dino_head_config": self.dino_head_config.model_dump(),
            "train_config": self.train_config.model_dump(),
            "loss_center": self.loss_fn.center,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_freq": self.checkpoint_freq,
            "teacher_backbone": self.model.teacher_backbone.state_dict(),
            "teacher_head": self.model.teacher_head.state_dict(),
            "student_backbone": self.model.student_backbone.state_dict(),
            "student_head": self.model.student_head.state_dict(),
        }

        torch.save(
            state_dict,
            os.path.join(self.checkpoint_path, f"{self.run_id}_{epoch}_checkpoint.pt"),
        )
