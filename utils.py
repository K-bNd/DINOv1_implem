"""Utility helpers for configs, checkpoints, scheduling, dataloaders, and DINO transforms."""

import math
import os
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torchvision
import torchvision.transforms.v2 as v2_transforms
from pydantic import BaseModel, ValidationError
from torch import nn
from torch.utils.data import DataLoader
from yaml import FullLoader, load

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)


def save_config(path: str, model: BaseModel) -> str:
    """Save a Pydantic configuration model to a JSON file on disk.

    Args:
        path (str): The path to the directory where the JSON file will be saved.
        model (BaseModel): The Pydantic model instance containing the configuration data to be saved.

    Returns:
        str: The path to the created config file.
    """
    config_path = os.path.join(path, f"{model.__repr_name__()}.json")
    with open(config_path, "w") as f:
        f.write(model.model_dump_json())

    return config_path


def get_configs(args: dict[str, Any], options: list[str]) -> dict[str, BaseModel]:
    """Load and validate YAML configs from argparse options using Pydantic.

    Args:
        args (dict[str, Any]): Dictionary containing arguments parsed from command line using argparse.
        options (list[str]): List of option names corresponding to keys in `args` pointing
            to YAML config file paths (in order: `ConfigDINO`, `ConfigDINO_Head`,
            `ConfigDataset`, `ConfigTrain`).

    Returns:
        dict[str, BaseModel]: Dictionary mapping option names to validated Pydantic config models.
    """
    configs: dict[str, BaseModel] = {}
    config_types = [ConfigDINO, ConfigDINO_Head, ConfigDataset, ConfigTrain]

    for idx, option in enumerate(options):
        with open(args[option]) as f:
            try:
                configs[option] = config_types[idx](**load(f, Loader=FullLoader))
            except ValidationError as err:
                print(err)

    return configs


def get_latest_file(folder_path: str) -> str:
    """Get the most recently modified file from a folder.

    Args:
        folder_path (str): The path to the folder containing the files.

    Returns:
        str: The path to the most recently modified file.

    Raises:
        FileNotFoundError: If `folder_path` contains no files.
    """
    files = os.listdir(folder_path)
    if not files:
        raise FileNotFoundError("No checkpoint files found at given path")
    latest_file = max(
        files, key=lambda f: os.path.getmtime(os.path.join(folder_path, f))
    )
    return os.path.join(folder_path, latest_file)


def cosine_scheduler(
    iters: int, total_iterations: int, initial_value: float, final_value: float
) -> float:
    """Calculate a schedule value based on a cosine decay function.

    The schedule starts at `initial_value` and converges to `final_value` over
    `total_iterations` steps following a half-cosine curve.

    Args:
        iters (int): The current iteration number.
        total_iterations (int): The total number of iterations for the schedule.
        initial_value (float): The initial value.
        final_value (float): The final value.

    Returns:
        float: The scheduled value for the current iteration.
    """
    return (
        final_value
        + (initial_value - final_value)
        * (1 + math.cos(math.pi * iters / total_iterations))
        / 2
    )


def get_random_apply(
    transforms: list[v2_transforms.Transform], prob: float = 0.5
) -> v2_transforms.RandomApply:
    """Create a `RandomApply` transform wrapper with the given probability.

    Args:
        transforms (list[v2_transforms.Transform]): List of transforms to apply randomly.
        prob (float, optional): Probability (between 0.0 and 1.0) of applying the transforms.
            Defaults to 0.5.

    Returns:
        v2_transforms.RandomApply: Configured `RandomApply` instance.
    """
    return v2_transforms.RandomApply(nn.ModuleList(transforms), p=prob)


def init_dataloader(
    dataset_name: str,
    root: str,
    batch_size: int,
    device: str,
    transforms: Callable | None = None,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    for_eval: bool = False,
) -> list[torch.utils.data.DataLoader | None]:
    """Initialize dataloaders for training and testing datasets.

    Args:
        dataset_name (str): Name of the dataset to load. Supported options include
            `"CIFAR10"`, `"CIFAR100"`, `"ImageNet"`, `"Imagenette"`, `"STL10"`, or any
            `ImageFolder`-compatible directory at `root`.
        root (str): The path to the directory where the dataset is stored.
        batch_size (int): The number of samples per batch for loading data.
        device (str): The device to use for training (`"cuda"` or `"cpu"`).
        transforms (Callable | None, optional): Callable performing transformations on samples.
            Defaults to None.
        num_workers (int, optional): Number of subprocesses to use for data loading.
            Defaults to 0.
        pin_memory (bool | None, optional): Whether to copy tensors into CUDA pinned
            memory. Defaults to True when device starts with `"cuda"` and `num_workers > 0`.
        for_eval (bool, optional): Whether dataloaders are created for evaluation
            (uses labeled STL10 `"train"` split, disables training shuffle/generator and
            `persistent_workers`, and suppresses training augmentation warnings).
            Defaults to False.

    Returns:
        list[DataLoader | None]: Two-element list `[train_dataloader, test_dataloader]`,
            where `test_dataloader` is `None` if no test/validation split exists.
    """
    train_dataset = None
    test_dataset = None
    match dataset_name:
        case "CIFAR10":
            if not for_eval:
                warnings.warn(
                    "Current transformations are adapted to the ImageNet dataset"
                )
            train_dataset = torchvision.datasets.CIFAR10(
                root,
                train=True,
                download=True,
                transform=transforms,
            )
            test_dataset = torchvision.datasets.CIFAR10(
                root,
                train=False,
                download=True,
                transform=transforms,
            )
        case "CIFAR100":
            if not for_eval:
                warnings.warn(
                    "Current transformations are adapted to the ImageNet dataset"
                )
            train_dataset = torchvision.datasets.CIFAR100(
                root,
                train=True,
                download=True,
                transform=transforms,
            )
            test_dataset = torchvision.datasets.CIFAR100(
                root, train=False, download=True, transform=transforms
            )
        case "ImageNet":
            train_dataset = torchvision.datasets.ImageNet(
                root,
                split="train",
                transform=transforms,
            )
            test_dataset = torchvision.datasets.ImageNet(
                root, split="val", transform=transforms
            )
        case "Imagenette":
            train_dataset = torchvision.datasets.Imagenette(
                root,
                download=True,
                split="train",
                size="160px",
                transform=transforms,
            )
            test_dataset = torchvision.datasets.Imagenette(
                root, download=True, split="val", size="160px", transform=transforms
            )
        case "STL10":
            train_split = "train" if for_eval else "unlabeled"
            train_dataset = torchvision.datasets.STL10(
                root,
                split=train_split,
                download=True,
                transform=transforms,
            )
            test_dataset = torchvision.datasets.STL10(
                root, split="test", download=True, transform=transforms
            )
        case _:
            warnings.warn("Unsupported dataset detected, will try to load it from disk")
            train_dataset = torchvision.datasets.ImageFolder(
                root,
                transform=transforms,
            )

    if pin_memory is None:
        pin_memory = device.startswith("cuda") and num_workers > 0
    persistent_workers = num_workers > 0 and not for_eval

    train_dataloader = DataLoader(
        train_dataset,
        batch_size,
        shuffle=not for_eval,
        generator=torch.Generator() if not for_eval else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_dataloader = (
        DataLoader(
            test_dataset,
            batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
        if test_dataset is not None
        else None
    )
    return [train_dataloader, test_dataloader]


class DataTransformDINO:
    """Multi-crop image augmentation pipeline for DINOv1 self-supervised training."""

    def __init__(
        self,
        dataset_config: ConfigDataset,
        model_config: ConfigDINO,
    ) -> None:
        """Initialize global and local crop augmentation pipelines.

        Args:
            dataset_config (ConfigDataset): Dataset configuration with crop sizes and normalization stats.
            model_config (ConfigDINO): DINO model configuration.
        """
        flip_and_color_jitter = v2_transforms.Compose(
            [
                v2_transforms.RandomHorizontalFlip(p=0.5),
                v2_transforms.RandomApply(
                    [
                        v2_transforms.ColorJitter(
                            brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1
                        )
                    ],
                    p=0.8,
                ),
                v2_transforms.RandomGrayscale(p=0.2),
            ]
        )
        normalize = v2_transforms.Compose(
            [
                v2_transforms.ToImage(),
                v2_transforms.ToDtype(torch.float32, scale=True),
                v2_transforms.Normalize(
                    dataset_config.dataset_means, dataset_config.dataset_stds
                ),
            ]
        )

        # first global crop
        self.global_transfo1 = v2_transforms.Compose(
            [
                v2_transforms.RandomResizedCrop(
                    dataset_config.img_size,
                    scale=dataset_config.global_crop_ratio,
                    interpolation=v2_transforms.InterpolationMode.BICUBIC,
                ),
                flip_and_color_jitter,
                v2_transforms.GaussianBlur(7),
                normalize,
            ]
        )

        # second global crop
        self.global_transfo2 = v2_transforms.Compose(
            [
                v2_transforms.RandomResizedCrop(
                    dataset_config.img_size,
                    scale=dataset_config.global_crop_ratio,
                    interpolation=v2_transforms.InterpolationMode.BICUBIC,
                ),
                flip_and_color_jitter,
                get_random_apply(
                    [v2_transforms.GaussianBlur(7)], prob=0.1
                ),  # TODO: magic number
                v2_transforms.RandomSolarize(128, p=0.2),
                normalize,
            ]
        )

        # transformation for the local small crops
        self.local_crops_number = dataset_config.nb_local_crops
        self.local_transfo = v2_transforms.Compose(
            [
                v2_transforms.RandomResizedCrop(
                    dataset_config.local_crop_size,
                    scale=dataset_config.local_crop_ratio,
                    interpolation=v2_transforms.InterpolationMode.BICUBIC,
                ),
                flip_and_color_jitter,
                get_random_apply(
                    [v2_transforms.GaussianBlur(7)], prob=0.5
                ),  # TODO: magic number
                normalize,
            ]
        )

        self.model_config = model_config
        self.dataset_config = dataset_config

    def __call__(self, image: Any) -> list[torch.Tensor]:
        """Apply global and local crop augmentations to an input image.

        Args:
            image (Any): Input PIL image or tensor compatible with `torchvision.transforms.v2`.

        Returns:
            list[torch.Tensor]: Two global crop tensors followed by `nb_local_crops` local crop tensors.
        """
        if self.dataset_config.img_size:
            image = v2_transforms.Resize(self.dataset_config.img_size)(image)
        crops = []
        crops.append(self.global_transfo1(image))
        crops.append(self.global_transfo2(image))
        for _ in range(self.local_crops_number):
            crops.append(self.local_transfo(image))
        return crops
