"""Training entry point for DINOv1 self-supervised pretraining."""

import argparse
import datetime
import json
import os
import time
from typing import Any

import torch
import wandb
from torch.cuda import manual_seed_all as set_cuda_seed

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)
from hf_utils import create_model_card
from Trainer import Trainer
from utils import get_configs, get_latest_file, save_config


def save_training_data(
    trainer: Trainer,
    save_path: str,
    wandb_url: str | None = None,
) -> None:
    """Save training configurations, model weights, eval metrics, and model card to disk.

    Args:
        trainer (Trainer): An instance of the Trainer class containing the training configurations
            and model state.
        save_path (str): The path to the directory where the training data will be saved.
        wandb_url (str | None, optional): Optional WandB run URL to include in the model card.
            Defaults to None.

    Raises:
        OSError: If there's an error creating the directory or saving the files.
    """
    os.makedirs(save_path, exist_ok=True)
    save_config(save_path, trainer.dataset_config)
    save_config(save_path, trainer.dino_config)
    save_config(save_path, trainer.dino_head_config)
    save_config(save_path, trainer.train_config)
    if trainer.last_eval_metrics:
        with open(os.path.join(save_path, "eval_metrics.json"), "w") as f:
            json.dump(trainer.last_eval_metrics, f, indent=2)
    card = create_model_card(
        dino_config=trainer.dino_config,
        dino_head_config=trainer.dino_head_config,
        dataset_config=trainer.dataset_config,
        train_config=trainer.train_config,
        eval_metrics=trainer.last_eval_metrics or None,
        wandb_url=wandb_url,
    )
    card.save(os.path.join(save_path, "README.md"))
    student_path = os.path.join(save_path, "student_backbone.pt")
    teacher_path = os.path.join(save_path, "teacher_backbone.pt")

    try:
        torch.save(trainer.model.student_backbone.state_dict(), student_path)
        torch.save(trainer.model.teacher_backbone.state_dict(), teacher_path)
    except OSError as err:
        raise OSError(f"Error saving model weights: {err}") from err


def train_from_checkpoint(
    save_path: str,
    checkpoint_path: str,
    device: str,
) -> None:
    """Resume training from the latest checkpoint at the specified path.

    Args:
        save_path (str): The path to the directory where the resumed training data will be saved.
        checkpoint_path (str): The path to the checkpoint directory containing the previously trained model state.
        device (str): The device to use for training ("cuda" or "cpu").

    Raises:
        OSError: If there's an error loading the checkpoint file.
    """
    try:
        checkpoint = torch.load(
            get_latest_file(checkpoint_path),
            map_location=device,
            weights_only=False,
        )
    except OSError as err:
        raise OSError(f"Error loading checkpoint file: {err}") from err

    dino_config = ConfigDINO(**checkpoint["dino_config"])
    dino_head_config = ConfigDINO_Head(**checkpoint["dino_head_config"])
    dataset_config = ConfigDataset(**checkpoint["dataset_config"])
    train_config = ConfigTrain(**checkpoint["train_config"])

    run = wandb.init(
        project="DINOv1",
        config=dino_config.model_dump()
        | dino_head_config.model_dump()
        | dataset_config.model_dump()
        | train_config.model_dump()
        | {"device": device},
        resume="allow",
        id=checkpoint["run_id"],
    )

    trainer = Trainer(
        run.id,
        dino_config,
        dino_head_config,
        dataset_config,
        train_config,
        device=device,
    )

    trainer.model.load_state_dict(checkpoint["model"])
    trainer.optimizer.load_state_dict(checkpoint["optimizer"])
    trainer.scaler.load_state_dict(checkpoint["scaler"])
    trainer.scheduler.load_state_dict(checkpoint["scheduler"])
    trainer.training_dtype = checkpoint["training_dtype"]
    trainer.amp_enabled = checkpoint["amp_enabled"]
    trainer.loss_fn.center = checkpoint["loss_center"]

    start_time = time.time()

    trainer.train(warmup=False, start_epoch=checkpoint["epoch"] + 1)

    model_dir = os.path.join(save_path, f"{trainer.dataset_config.name}_{run.id}")

    save_training_data(trainer, model_dir, wandb_url=getattr(run, "url", None))

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))

    print(f"New training phase took {total_time_str} !")


def train(
    configs: dict[str, Any],
    save_path: str,
    start_from_checkpoint: bool,
) -> None:
    """Train a DINO model based on the provided configurations.

    Args:
        configs (dict[str, Any]): A dictionary containing the training configurations,
            including model architectures, dataset settings, and training hyperparameters.
        save_path (str): The path to the directory where the training data (configurations, model weights)
            will be saved.
        start_from_checkpoint (bool): If True, training resumes from the latest checkpoint
            in `configs["train_config"].checkpoint_path`.

    Raises:
        OSError: If `start_from_checkpoint` is True but no checkpoint is found.
    """
    set_cuda_seed(configs["train_config"].seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if start_from_checkpoint:
        train_from_checkpoint(
            save_path,
            configs["train_config"].checkpoint_path,
            device,
        )
        return

    run = wandb.init(
        project="DINOv1",
        config=configs["dino_config"].model_dump()
        | configs["dino_head_config"].model_dump()
        | configs["dataset_config"].model_dump()
        | configs["train_config"].model_dump()
        | {"device": device},
        resume=start_from_checkpoint,
    )

    trainer = Trainer(
        run.id,
        configs["dino_config"],
        configs["dino_head_config"],
        configs["dataset_config"],
        configs["train_config"],
        device=device,
    )

    start_time = time.time()

    trainer.train()

    model_dir = os.path.join(save_path, f"{configs['dataset_config'].name}_{run.id}")

    save_training_data(trainer, model_dir, wandb_url=getattr(run, "url", None))

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))

    print(f"Training took {total_time_str} !")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv1 training script")

    parser.add_argument(
        "--dino-config",
        type=str,
        default="configs/dino.yml",
        help="Config YAML file for DINO hyperparameters",
    )
    parser.add_argument(
        "--dino_head-config",
        type=str,
        default="configs/dino_head.yml",
        help="Config YAML file for DINO head hyperparameters",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="./configs/stl10.yml",
        help="Config YAML file for the dataset",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="training_output",
        help="Where to save the model after training",
    )
    parser.add_argument(
        "--train-config",
        type=str,
        default="./configs/default_train.yml",
        help="Config YAML file for training hyperparameters",
    )

    parser.add_argument(
        "--start-from-checkpoint",
        action="store_true",
        help="Resume training from latest checkpoint",
    )

    args = vars(parser.parse_args())

    train_configs: dict = get_configs(
        args, ["dino_config", "dino_head_config", "dataset_config", "train_config"]
    )

    os.makedirs(args["save_path"], exist_ok=True)

    train(
        train_configs,
        args["save_path"],
        args["start_from_checkpoint"],
    )
