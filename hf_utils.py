"""Utilities for generating HuggingFace model cards and uploading DINOv1 models."""

import argparse
import json
import math
import os
from typing import Any

from huggingface_hub import EvalResult, HfApi, ModelCard, ModelCardData

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)

_DATASET_IDS: dict[str, str] = {
    "CIFAR10": "uoft-cs/cifar10",
    "CIFAR100": "uoft-cs/cifar100",
    "ImageNet": "ILSVRC/imagenet-1k",
    "Imagenette": "frgfm/imagenette",
    "STL10": "tanganke/stl10",
}

_METRIC_LABELS: dict[str, str] = {
    "eval/knn_acc": "kNN Accuracy",
    "knn_acc": "kNN Accuracy",
    "knn": "kNN Accuracy",
    "eval/linear_acc": "Linear Probe Accuracy",
    "linear_acc": "Linear Probe Accuracy",
    "linear": "Linear Probe Accuracy",
    "loss": "DINO Loss",
    "kl_div": "KL Divergence (Teacher || Student)",
}


def _label_for_metric(key: str) -> str:
    if key in _METRIC_LABELS:
        return _METRIC_LABELS[key]
    stripped = key.removeprefix("eval/").removeprefix("test/").removeprefix("val/")
    if stripped in _METRIC_LABELS:
        return _METRIC_LABELS[stripped]
    return key


def _format_metric_value(value: float) -> str:
    if math.isnan(value):
        return "N/A"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.4f}"


def _config_table(title: str, config: Any) -> str:
    config_dict: dict[str, Any] = config.model_dump()
    rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in config_dict.items())
    return f"### {title}\n\n| Parameter | Value |\n|-----------|-------|\n{rows}"


def create_model_card(
    dino_config: ConfigDINO,
    dino_head_config: ConfigDINO_Head,
    dataset_config: ConfigDataset,
    train_config: ConfigTrain,
    eval_metrics: dict[str, float] | None = None,
    pipeline_tag: str = "image-feature-extraction",
    model_name: str | None = None,
    wandb_url: str | None = None,
) -> ModelCard:
    """Build a HuggingFace ModelCard for a trained DINOv1 model.

    Args:
        dino_config (ConfigDINO): DINO model/distillation configuration.
        dino_head_config (ConfigDINO_Head): DINO projection head configuration.
        dataset_config (ConfigDataset): Dataset configuration used for training.
        train_config (ConfigTrain): Training hyperparameter configuration.
        eval_metrics (dict[str, float] | None): Optional evaluation metrics dict
            (e.g. `{"eval/knn_acc": 0.72, "eval/linear_acc": 0.76}`).
        pipeline_tag (str): HuggingFace pipeline tag. Defaults to
            "image-feature-extraction".
        model_name (str | None): Optional short model identifier. Defaults to
            `dino-{backbone_model}-patch{patch_size}-{dataset_name}`.
        wandb_url (str | None): Optional WandB run URL for training logs.

    Returns:
        ModelCard: Card ready to save locally or push to the HuggingFace Hub.
    """
    dataset_id = _DATASET_IDS.get(dataset_config.name, dataset_config.name)
    if model_name is None:
        model_name = (
            f"dino-{dino_config.backbone_model}"
            f"-patch{dino_config.patch_size}-{dataset_config.name.lower()}"
        )

    eval_results: list[EvalResult] = []
    if eval_metrics:
        for key, value in eval_metrics.items():
            if not math.isfinite(value):
                continue
            eval_results.append(
                EvalResult(
                    task_type=pipeline_tag,
                    dataset_type=dataset_id,
                    dataset_name=dataset_id,
                    metric_type=key.replace("/", "_"),
                    metric_value=round(float(value), 4),
                    metric_name=_label_for_metric(key),
                )
            )

    tags = [
        pipeline_tag,
        "dino",
        "dinov1",
        "self-supervised-learning",
        "pytorch",
        "timm",
        dino_config.backbone_model,
        dataset_config.name.lower(),
    ]
    card_data = ModelCardData(
        language="en",
        license="mit",
        library_name="pytorch",
        model_name=model_name,
        tags=tags,
        datasets=[dataset_id],
        pipeline_tag=pipeline_tag,
        eval_results=eval_results or None,
    )

    sections: list[str] = []
    if eval_metrics:
        eval_rows = "\n".join(
            f"| {_label_for_metric(k)} | {_format_metric_value(v)} |"
            for k, v in eval_metrics.items()
        )
        sections.append(
            f"## Evaluation Results\n\n| Metric | Value |\n|--------|-------|\n{eval_rows}"
        )

    config_sections = "\n\n".join(
        [
            _config_table("DINO Configuration", dino_config),
            _config_table("DINO Head Configuration", dino_head_config),
            _config_table("Dataset Configuration", dataset_config),
            _config_table("Training Configuration", train_config),
        ]
    )
    sections.append(f"## Configuration\n\n{config_sections}")

    if wandb_url:
        sections.append(
            f"## Training Logs\n\nFull training curves available on [WandB]({wandb_url})."
        )

    results_and_configs = "\n\n".join(sections)

    dataset_link = (
        f"[{dataset_id}](https://huggingface.co/datasets/{dataset_id})"
        if "/" in dataset_id
        else dataset_id
    )

    content = f"""---
{card_data.to_yaml()}
---

# {model_name}

Trained with [DINOv1_implem](https://github.com/K-bNd/DINOv1_implem), a PyTorch implementation of [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294).

- **Task:** {pipeline_tag}
- **Architecture:** `{dino_config.backbone_model}` (patch size `{dino_config.patch_size}`, out dim `{dino_config.out_dim}`)
- **Dataset:** {dataset_link}
- **Framework:** PyTorch + timm

{results_and_configs}

## Usage

```python
from eval import extract_model

model = extract_model("path/to/downloaded/model_folder")
# Uses student_backbone by default; teacher_backbone is also loaded when present.
```
"""
    return ModelCard(content.strip() + "\n")


def load_training_artifacts(
    model_dir: str,
) -> tuple[
    ConfigDINO,
    ConfigDINO_Head,
    ConfigDataset,
    ConfigTrain,
    dict[str, float] | None,
]:
    """Load saved Pydantic configs and optional eval_metrics.json from a training output folder."""
    with open(os.path.join(model_dir, "ConfigDINO.json")) as f:
        dino_config = ConfigDINO(**json.load(f))
    with open(os.path.join(model_dir, "ConfigDINO_Head.json")) as f:
        dino_head_config = ConfigDINO_Head(**json.load(f))
    with open(os.path.join(model_dir, "ConfigDataset.json")) as f:
        dataset_config = ConfigDataset(**json.load(f))
    with open(os.path.join(model_dir, "ConfigTrain.json")) as f:
        train_config = ConfigTrain(**json.load(f))

    eval_metrics: dict[str, float] | None = None
    metrics_path = os.path.join(model_dir, "eval_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            eval_metrics = json.load(f)

    return dino_config, dino_head_config, dataset_config, train_config, eval_metrics


def upload_model_to_hub(
    model_dir: str,
    repo_id: str,
    *,
    eval_metrics: dict[str, float] | None = None,
    wandb_url: str | None = None,
    pipeline_tag: str = "image-feature-extraction",
    private: bool = False,
    dry_run: bool = False,
    commit_message: str | None = None,
) -> str:
    """Generate a ModelCard README.md and upload a trained model folder to HuggingFace Hub.

    Args:
        model_dir (str): Path to the training output folder containing weights and config JSON files.
        repo_id (str): Target HuggingFace repo ID (e.g. "K-bNd/dino-vit-small-stl10").
        eval_metrics (dict[str, float] | None): Optional metrics override; falls back to
            `eval_metrics.json` inside `model_dir` if present.
        wandb_url (str | None): Optional WandB run URL to link in the model card.
        pipeline_tag (str): HuggingFace pipeline tag.
        private (bool): Whether to create the Hub repo as private.
        dry_run (bool): If True, writes README.md locally without uploading.
        commit_message (str | None): Optional Hub commit message.

    Returns:
        str: Path to the written README.md when `dry_run=True`, else the Hub URL.
    """
    dino_config, dino_head_config, dataset_config, train_config, saved_metrics = (
        load_training_artifacts(model_dir)
    )
    metrics = eval_metrics if eval_metrics is not None else saved_metrics

    card = create_model_card(
        dino_config=dino_config,
        dino_head_config=dino_head_config,
        dataset_config=dataset_config,
        train_config=train_config,
        eval_metrics=metrics,
        pipeline_tag=pipeline_tag,
        model_name=repo_id.split("/")[-1],
        wandb_url=wandb_url,
    )
    readme_path = os.path.join(model_dir, "README.md")
    card.save(readme_path)

    if dry_run:
        print(f"Dry run: saved model card to {readme_path}")
        return readme_path

    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=model_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message or f"Upload {repo_id}",
    )
    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded model to {url}")
    return url


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate a HuggingFace model card and upload a trained DINOv1 model"
    )
    parser.add_argument(
        "--model-folder",
        type=str,
        required=True,
        help="Path to training output folder (e.g. ./training_output/STL10_xxx)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Target HuggingFace repository ID (e.g. K-bNd/dino-vit-small-stl10)",
    )
    parser.add_argument(
        "--eval-metrics",
        type=str,
        default=None,
        help="Optional JSON dict of evaluation metrics (e.g. '{\"eval/knn_acc\": 0.72}')",
    )
    parser.add_argument(
        "--wandb-url",
        type=str,
        default=None,
        help="Optional WandB run URL to include in the model card",
    )
    parser.add_argument(
        "--pipeline-tag",
        type=str,
        default="image-feature-extraction",
        help="HuggingFace pipeline tag",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HuggingFace repository as private",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write README.md locally without uploading to HuggingFace Hub",
    )

    args = parser.parse_args()
    parsed_metrics = json.loads(args.eval_metrics) if args.eval_metrics else None

    upload_model_to_hub(
        model_dir=args.model_folder,
        repo_id=args.repo_id,
        eval_metrics=parsed_metrics,
        wandb_url=args.wandb_url,
        pipeline_tag=args.pipeline_tag,
        private=args.private,
        dry_run=args.dry_run,
    )
