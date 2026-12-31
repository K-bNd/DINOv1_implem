"""Evaluation utilities (kNN and linear probe) for trained DINOv1 backbones."""

import argparse
import json
import os
from typing import Literal

import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as v2_transforms
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)
from models.DINO import DINO
from utils import init_dataloader


def extract_model(path: str, device: str | None = None) -> DINO:
    """Extract a DINO model and saved configs from a training output directory.

    Args:
        path (str): Path to the folder containing config JSON files and model weights.
        device (str | None, optional): Device to load the model onto. Defaults to CUDA
            if available, else CPU.

    Returns:
        DINO: Complete model loaded in evaluation mode.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(path, "ConfigTrain.json")) as f:
        config_train: dict = json.load(f)
    with open(os.path.join(path, "ConfigDataset.json")) as f:
        config_dataset: dict = json.load(f)
    with open(os.path.join(path, "ConfigDINO_Head.json")) as f:
        config_dino_head: dict = json.load(f)
    with open(os.path.join(path, "ConfigDINO.json")) as f:
        config_dino: dict = json.load(f)

    model = DINO(
        ConfigDINO(**config_dino),
        ConfigDINO_Head(**config_dino_head),
        ConfigDataset(**config_dataset),
        ConfigTrain(**config_train),
    ).to(device)
    model.student_backbone.load_state_dict(
        torch.load(os.path.join(path, "student_backbone.pt"), map_location=device)
    )
    teacher_path = os.path.join(path, "teacher_backbone.pt")
    if os.path.exists(teacher_path):
        model.teacher_backbone.load_state_dict(
            torch.load(teacher_path, map_location=device)
        )

    model.eval()

    return model


class LinearClassifier(nn.Module):
    """Single linear classification head used for frozen-feature linear probing."""

    def __init__(self, dim: int, nb_classes: int = 10) -> None:
        """Initialize the linear classifier.

        Args:
            dim (int): Input feature dimension.
            nb_classes (int, optional): Number of target classes. Defaults to 10.
        """
        super().__init__()
        self.dim = dim
        self.nb_classes = nb_classes
        self.model = nn.Linear(dim, nb_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class logits for input feature vectors.

        Args:
            x (torch.Tensor): Feature tensor of shape `(batch_size, dim)`.

        Returns:
            torch.Tensor: Class logits of shape `(batch_size, nb_classes)`.
        """
        return self.model(x)


class Evaluator:
    """Evaluates a frozen DINOv1 backbone using kNN and/or linear probing."""

    def __init__(
        self,
        model: DINO,
        device: str = "cuda",
        *,
        show_progress: bool = True,
        use_teacher: bool = False,
    ) -> None:
        """Initialize the Evaluator and build evaluation dataloaders.

        Args:
            model (DINO): Trained DINO model whose backbone will be evaluated.
            device (str, optional): Target device (`"cuda"` or `"cpu"`). Defaults to `"cuda"`.
            show_progress (bool, optional): Whether to display tqdm progress bars. Defaults to True.
            use_teacher (bool, optional): If True, extract features from `model.teacher_backbone`
                instead of `model.student_backbone`. Defaults to False.
        """
        self.model = model
        self.device = device
        self.use_teacher = use_teacher
        self.batch_size = model.train_config.batch_size
        self.num_workers = model.dataset_config.num_workers
        self.pin_memory = model.dataset_config.pin_memory
        self.knn_k = model.train_config.eval_knn_k
        self.linear_epochs = model.train_config.eval_linear_epochs
        self.show_progress = show_progress
        self.transform = self._build_transform()
        self.train_dataloader, self.test_dataloader = init_dataloader(
            model.dataset_config.name,
            model.dataset_config.root,
            self.batch_size,
            device,
            transforms=self.transform,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            for_eval=True,
        )

    def _build_transform(self) -> v2_transforms.Compose:
        target_size = self.model.dataset_config.img_size
        transforms_list = [
            v2_transforms.Resize(
                target_size,
                interpolation=v2_transforms.InterpolationMode.BICUBIC,
            ),
            v2_transforms.CenterCrop(target_size),  # type: ignore
            v2_transforms.ToImage(),
            v2_transforms.ToDtype(torch.float32, scale=True),
            v2_transforms.Normalize(
                self.model.dataset_config.dataset_means,
                self.model.dataset_config.dataset_stds,
            ),
        ]
        return v2_transforms.Compose(transforms_list)

    def _extract_split_features(
        self, dataloader: DataLoader, split_name: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        all_features = []
        all_targets = []
        loop = tqdm(
            dataloader,
            desc=f"Extracting {split_name} features",
            total=len(dataloader),
            disable=not self.show_progress,
            ascii=True,
        )
        for imgs, target in loop:
            imgs = imgs.to(self.device, non_blocking=True)
            if self.use_teacher:
                feats = self.model.teacher_backbone(imgs)
            else:
                feats = self.model(imgs, training=False)
            if feats.ndim > 2:
                feats = feats.flatten(start_dim=1)
            all_features.append(feats.detach().cpu())
            all_targets.append(torch.as_tensor(target).detach().cpu())
        return torch.cat(all_features, dim=0), torch.cat(all_targets, dim=0)

    def extract_features(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract frozen backbone features and labels for both train and test splits.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                `(train_features, train_targets, test_features, test_targets)` on CPU.

        Raises:
            ValueError: If the dataset has no train or test/validation split.
        """
        if self.train_dataloader is None or self.test_dataloader is None:
            raise ValueError(
                f"Cannot evaluate dataset '{self.model.dataset_config.name}': no test/validation split available."
            )
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                train_features, train_targets = self._extract_split_features(
                    self.train_dataloader, "train"
                )
                test_features, test_targets = self._extract_split_features(
                    self.test_dataloader, "test"
                )
        finally:
            self.model.train(was_training)
        return train_features, train_targets, test_features, test_targets

    def eval(
        self, name: Literal["knn", "linear", "both"] | str
    ) -> float | dict[str, float]:
        """Run the requested evaluation protocol on the frozen backbone.

        Args:
            name (Literal["knn", "linear", "both"] | str): Evaluation method to run.

        Returns:
            float | dict[str, float]: Accuracy score for `"knn"` or `"linear"`, or
                `{"knn": knn_acc, "linear": linear_acc}` for `"both"`.

        Raises:
            ValueError: If `name` is not one of `"knn"`, `"linear"`, or `"both"`.
        """
        match name:
            case "knn":
                acc = self.eval_knn()
                print(f"kNN accuracy: {acc:.4f}")
                return acc
            case "linear":
                acc = self.eval_linear()
                print(f"Linear classifier accuracy: {acc:.4f}")
                return acc
            case "both":
                features = self.extract_features()
                knn_acc = self.eval_knn(features=features)
                linear_acc = self.eval_linear(features=features)
                print(f"kNN accuracy: {knn_acc:.4f}")
                print(f"Linear classifier accuracy: {linear_acc:.4f}")
                return {"knn": knn_acc, "linear": linear_acc}
            case _:
                raise ValueError(f"Unsupported evaluation method: {name}")

    def eval_knn(
        self,
        n_neighbors: int | None = None,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
    ) -> float:
        """Measure accuracy with a distance-weighted kNN classifier.

        Args:
            n_neighbors (int | None, optional): Number of neighbors `k`. Defaults to
                `self.knn_k`.
            features (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, optional):
                Pre-extracted `(train_features, train_targets, test_features, test_targets)`.
                Extracted automatically if None. Defaults to None.

        Returns:
            float: Top-1 kNN classification accuracy on the test split.
        """
        print("eval_knn")
        if features is None:
            features = self.extract_features()
        train_features, train_targets, test_features, test_targets = features

        x_train = F.normalize(train_features.float(), dim=-1).numpy()
        x_test = F.normalize(test_features.float(), dim=-1).numpy()
        y_train = train_targets.numpy()
        y_test = test_targets.numpy()

        k = min(n_neighbors if n_neighbors is not None else self.knn_k, len(x_train))
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(x_train, y_train)
        y_pred = knn.predict(x_test)
        return float(accuracy_score(y_test, y_pred))

    def accuracy(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute top-1 classification accuracy for a batch.

        Args:
            logits (torch.Tensor): Predicted class logits of shape `(batch_size, num_classes)`.
            targets (torch.Tensor): Ground-truth class indices of shape `(batch_size,)`.

        Returns:
            torch.Tensor: Scalar mean accuracy tensor.
        """
        y_pred = logits.argmax(dim=1)
        return torch.mean((y_pred == targets).float())

    def eval_linear(
        self,
        epochs: int | None = None,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        | None = None,
        *,
        lr: float | None = None,
        weight_decay: float = 1e-4,
    ) -> float:
        """Measure accuracy by training a linear classifier on L2-normalized features.

        Runs deterministically using `self.model.train_config.seed` inside
        `torch.random.fork_rng` so global RNG state is preserved.

        Args:
            epochs (int | None, optional): Number of linear probe training epochs.
                Defaults to `self.linear_epochs`.
            features (tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, optional):
                Pre-extracted `(train_features, train_targets, test_features, test_targets)`.
                Extracted automatically if None. Defaults to None.
            lr (float | None, optional): Learning rate override for SGD. Defaults to
                `max(0.05 * self.batch_size / 256, 1e-3)`.
            weight_decay (float, optional): L2 weight decay coefficient for SGD.
                Defaults to `1e-4`.

        Returns:
            float: Top-1 linear probe accuracy on the test split.
        """
        print("eval_linear")
        if features is None:
            features = self.extract_features()
        train_features, train_targets, test_features, test_targets = features

        train_features = F.normalize(train_features.float(), dim=-1)
        test_features = F.normalize(test_features.float(), dim=-1)

        num_epochs = epochs if epochs is not None else self.linear_epochs
        backbone_dim = train_features.shape[-1]
        seed = self.model.train_config.seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            classifier = LinearClassifier(
                dim=backbone_dim, nb_classes=self.model.dataset_config.num_classes
            ).to(self.device)
            classifier.train()
            resolved_lr = (
                lr if lr is not None else max(0.05 * self.batch_size / 256, 1e-3)
            )
            optimizer = torch.optim.SGD(
                classifier.parameters(),
                lr=resolved_lr,
                momentum=0.9,
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, num_epochs)
            )
            criterion = nn.CrossEntropyLoss()

            loader_generator = torch.Generator().manual_seed(seed)
            feat_train_loader = DataLoader(
                TensorDataset(train_features, train_targets),
                batch_size=self.batch_size,
                shuffle=True,
                generator=loader_generator,
            )
            feat_test_loader = DataLoader(
                TensorDataset(test_features, test_targets),
                batch_size=self.batch_size,
                shuffle=False,
            )

            for epoch in range(1, num_epochs + 1):
                loop = tqdm(
                    feat_train_loader,
                    desc="Training loop for linear classifier evaluation",
                    total=len(feat_train_loader),
                    disable=not self.show_progress,
                    ascii=True,
                )
                loop.set_description(f"Epoch [{epoch}/{num_epochs}]")

                for feats, target in loop:
                    feats = feats.to(self.device)
                    target = target.to(self.device, dtype=torch.long)
                    optimizer.zero_grad()
                    outputs = classifier(feats)
                    loss = criterion(outputs, target)
                    loss.backward()
                    optimizer.step()
                    loop.set_postfix(
                        {
                            "loss": loss.item(),
                            "accuracy": self.accuracy(outputs, target).item(),
                        }
                    )
                scheduler.step()

            classifier.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for feats, target in feat_test_loader:
                    feats = feats.to(self.device)
                    target = target.to(self.device, dtype=torch.long)
                    outputs = classifier(feats)
                    preds = outputs.argmax(dim=1)
                    correct += (preds == target).sum().item()
                    total += target.size(0)

        return float(correct / total) if total > 0 else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv1 evaluation script")

    parser.add_argument(
        "--eval-name",
        type=str,
        default="linear",
        choices=["knn", "linear", "both"],
        help="The evaluation metric to use",
    )

    parser.add_argument(
        "--model-folder",
        type=str,
        default="./training_output/CIFAR10_qvmay5sl",
        help="Folder containing both the model and config files",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional override for batch size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional override for number of DataLoader workers",
    )
    parser.add_argument(
        "--knn-k",
        type=int,
        default=None,
        help="Optional override for number of neighbors in kNN evaluation",
    )
    parser.add_argument(
        "--linear-epochs",
        type=int,
        default=None,
        help="Optional override for number of epochs in linear evaluation",
    )
    parser.add_argument(
        "--use-teacher",
        action="store_true",
        help="Evaluate teacher_backbone instead of student_backbone",
    )

    args = vars(parser.parse_args())
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dino_model: DINO = extract_model(args["model_folder"], device=device)
    if args["batch_size"] is not None:
        dino_model.train_config.batch_size = args["batch_size"]
    if args["num_workers"] is not None:
        dino_model.dataset_config.num_workers = args["num_workers"]
    if args["knn_k"] is not None:
        dino_model.train_config.eval_knn_k = args["knn_k"]
    if args["linear_epochs"] is not None:
        dino_model.train_config.eval_linear_epochs = args["linear_epochs"]

    evaluator = Evaluator(
        dino_model,
        device=device,
        use_teacher=args["use_teacher"],
    )
    evaluator.eval(args["eval_name"])
