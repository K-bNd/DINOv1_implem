"""DINOv1 student-teacher self-distillation model wrapper."""

import warnings

import timm
import torch
from timm.layers import RmsNorm
from timm.models.eva import Eva
from torch import nn
from torchvision import models as torchvision_models

from configs.config_models import (
    ConfigDataset,
    ConfigDINO,
    ConfigDINO_Head,
    ConfigTrain,
)
from models.DINO_head import DINO_Head
from utils import cosine_scheduler


class DINO(nn.Module):
    """DINOv1 model implementation with student and EMA teacher networks."""

    def __init__(
        self,
        dino_config: ConfigDINO,
        dino_head_config: ConfigDINO_Head,
        dataset_config: ConfigDataset,
        train_config: ConfigTrain,
    ) -> None:
        """Initialize the DINOv1 student and teacher backbones and projection heads.

        Args:
            dino_config (ConfigDINO): DINO model and momentum schedule configuration.
            dino_head_config (ConfigDINO_Head): Projection head configuration.
            dataset_config (ConfigDataset): Dataset configuration.
            train_config (ConfigTrain): Training configuration.
        """
        super().__init__()

        self.model_config = dino_config
        self.train_config = train_config
        self.dataset_config = dataset_config
        self.backbone_type = dino_config.backbone_model
        self.teacher_momentum_start = dino_config.teacher_momentum_start
        self.teacher_momentum_end = dino_config.teacher_momentum_end

        self.student_backbone, self.teacher_backbone = self._init_backbone()

        self.student_head = DINO_Head(self.model_config.out_dim, dino_head_config)
        self.teacher_head = DINO_Head(self.model_config.out_dim, dino_head_config)

        self.teacher_backbone.load_state_dict(self.student_backbone.state_dict())
        self.teacher_head.load_state_dict(self.student_head.state_dict())

        for param in self.teacher_backbone.parameters():
            param.requires_grad = False
        for param in self.teacher_head.parameters():
            param.requires_grad = False

        if not self.dataset_config.img_size:
            self.dataset_config.img_size = 224

    def _init_backbone(
        self,
    ) -> tuple[nn.Module, nn.Module]:
        """Initialize student and teacher backbone models.

        Returns:
            tuple[nn.Module, nn.Module]: Tuple of `(student_backbone, teacher_backbone)`.
        """
        match self.backbone_type:
            case "vit_tiny":
                return timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=3,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                    dynamic_img_size=True,
                ), timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=3,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                )
            case "vit_small":
                return timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=6,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                    dynamic_img_size=True,
                ), timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=6,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                )
            case "vit_base":
                return timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=12,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                    dynamic_img_size=True,
                ), timm.models.VisionTransformer(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=12,
                    patch_size=self.model_config.patch_size,
                    reg_tokens=self.model_config.reg_tokens,
                )
            case "vit5_tiny" | "vit5_small" | "vit5_base":
                warnings.warn(
                    f"'{self.backbone_type}' uses timm.models.eva.Eva with ViT-5-style flags "
                    "(RMSNorm, QK-Norm, bias-free QKV, LayerScale, GELU MLP, APE + 2D RoPE, "
                    "4 register tokens), but is not an exact match to the ViT-5 paper "
                    "(arXiv:2602.08071): it omits the separate higher-frequency 2D RoPE "
                    "(theta=100) for register tokens.",
                    UserWarning,
                    stacklevel=2,
                )
                num_heads = {"vit5_tiny": 3, "vit5_small": 6, "vit5_base": 12}[
                    self.backbone_type
                ]
                img_size = self.dataset_config.img_size or 224
                vit5_kwargs = {
                    "img_size": img_size,
                    "patch_size": self.model_config.patch_size,
                    "num_classes": 0,
                    "global_pool": "token",
                    "embed_dim": self.model_config.out_dim,
                    "depth": 12,
                    "num_heads": num_heads,
                    "qkv_bias": False,
                    "qk_norm": True,
                    "init_values": 1e-4,
                    "num_reg_tokens": 4,
                    "no_embed_class": True,
                    "swiglu_mlp": False,
                    "use_abs_pos_emb": True,
                    "use_rot_pos_emb": True,
                    "rope_temperature": 10000.0,
                    "norm_layer": RmsNorm,
                    "dynamic_img_size": True,
                }
                return Eva(**vit5_kwargs), Eva(**vit5_kwargs)
            case "xcit_tiny":
                return timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=3,
                ), timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=3,
                )
            case "xcit_small":
                return timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=6,
                ), timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=6,
                )
            case "xcit_base":
                return timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=12,
                ), timm.models.Xcit(
                    img_size=self.dataset_config.img_size,  # type: ignore
                    patch_size=self.model_config.patch_size,
                    num_classes=0,
                    embed_dim=self.model_config.out_dim,
                    num_heads=12,
                )
            case _:
                if self.backbone_type in torchvision_models.__dict__:
                    student = torchvision_models.__dict__[self.backbone_type]()
                    teacher = torchvision_models.__dict__[self.backbone_type]()
                    embed_dim = student.fc.weight.shape[1]
                    student.fc = nn.Identity()
                    teacher.fc = nn.Identity()
                    self.model_config.out_dim = embed_dim
                    return student, teacher
                else:
                    raise ValueError(
                        f"Unsupported backbone model: {self.backbone_type}"
                    )

    def update_teacher(self, it: int, total_iterations: int) -> None:
        """Update teacher model parameters using EMA with a cosine momentum schedule.

        Args:
            it (int): Current iteration.
            total_iterations (int): Total number of iterations for training.
        """
        teacher_momentum = cosine_scheduler(
            it,
            total_iterations,
            self.teacher_momentum_start,
            self.teacher_momentum_end,
        )
        with torch.no_grad():
            for student_ps, teacher_ps in zip(
                self.student_backbone.parameters(),
                self.teacher_backbone.parameters(),
            ):
                teacher_ps.data.mul_(teacher_momentum).add_(
                    student_ps.data, alpha=1 - teacher_momentum
                )
            for student_ps, teacher_ps in zip(
                self.student_head.parameters(),
                self.teacher_head.parameters(),
            ):
                teacher_ps.data.mul_(teacher_momentum).add_(
                    student_ps.data, alpha=1 - teacher_momentum
                )

    def _student_forward(self, crops: list[torch.Tensor]) -> torch.Tensor:
        # Extract and group image sizes for efficient forward passes
        image_sizes = torch.tensor([crop.shape[-1] for crop in crops])

        nb_global_crops, _ = torch.unique_consecutive(image_sizes, return_counts=True)[
            1
        ]

        global_crops = torch.cat(crops[:nb_global_crops])
        local_crops = torch.cat(crops[nb_global_crops:])

        global_crops_output = self.student_backbone(global_crops)
        local_crops_output = self.student_backbone(local_crops)

        output = torch.cat((global_crops_output, local_crops_output))

        return self.student_head(output)

    @torch.no_grad()
    def _teacher_forward(self, global_crops: torch.Tensor) -> torch.Tensor:
        x = self.teacher_backbone(global_crops)
        x = self.teacher_head(x)

        return x

    def forward(
        self, x: list[torch.Tensor] | torch.Tensor, training: bool = False
    ) -> torch.Tensor | tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Run either backbone feature extraction or full student/teacher forward pass.

        Args:
            x (list[torch.Tensor] | torch.Tensor): List of crop tensors when `training=True`
                (first two are global crops), or a single image batch tensor when `training=False`.
            training (bool, optional): If True, runs both student and teacher networks and
                returns chunked projection head outputs. Defaults to False.

        Returns:
            torch.Tensor | tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
                Student backbone features when `training=False`, or `(student_out, teacher_out)`
                tuples of per-crop projection tensors when `training=True`.
        """
        if not training:
            with torch.no_grad():
                return self.student_backbone(x)

        global_crops = torch.cat(x[:2], dim=0)

        student_out = self._student_forward(x)
        teacher_out = self._teacher_forward(global_crops)

        student_out = student_out.chunk(len(x))
        teacher_out = teacher_out.chunk(2)

        return student_out, teacher_out
