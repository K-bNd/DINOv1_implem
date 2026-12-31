"""Self-distillation cross-entropy loss with centering and temperature scheduling for DINOv1."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from configs.config_models import ConfigDINO, ConfigTrain


class DINO_Loss(nn.Module):
    """DINOv1 cross-entropy distillation loss with teacher centering and sharpening."""

    def __init__(
        self, config: ConfigDINO, train_config: ConfigTrain, out_dim: int
    ) -> None:
        """Initialize the DINO loss and teacher temperature schedule.

        Args:
            config (ConfigDINO): DINO model and temperature configuration.
            train_config (ConfigTrain): Training configuration providing total epochs.
            out_dim (int): Output dimensionality of the projection head.
        """
        super().__init__()

        self.out_dim = out_dim
        self.teacher_temp = config.teacher_temp_start
        self.teacher_temp_schedule = np.concatenate(
            (
                np.linspace(
                    config.teacher_temp_start,
                    config.teacher_temp_end,
                    config.teacher_temp_epochs,
                ),
                np.ones(max(0, train_config.epochs - config.teacher_temp_epochs))
                * config.teacher_temp_end,
            )
        )
        self.student_temp = config.student_temp
        self.center_momentum = config.center_momentum

        self.register_buffer("center", torch.zeros(1, self.out_dim))
        self.last_kl_div: float = 0.0

    @torch.no_grad()
    def update_center(self, teacher_out: tuple[torch.Tensor, ...]) -> None:
        """Update the exponential moving average center using teacher outputs.

        Args:
            teacher_out (tuple[torch.Tensor, ...]): Teacher output tensors for each global crop.
        """
        batch_center = torch.cat(teacher_out).mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (
            1 - self.center_momentum
        )

    def update_teacher_temp(self, epoch: int) -> None:
        """Update the teacher softmax temperature for the given epoch.

        Args:
            epoch (int): Zero-based current epoch index.
        """
        self.teacher_temp = self.teacher_temp_schedule[epoch]

    def forward(
        self,
        _student_out: tuple[torch.Tensor, ...],
        _teacher_out: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Compute the DINO cross-entropy loss across mismatched student/teacher views.

        Also updates `self.last_kl_div` and the running teacher `self.center`.

        Args:
            _student_out (tuple[torch.Tensor, ...]): Student output logits per crop view.
            _teacher_out (tuple[torch.Tensor, ...]): Teacher output logits per global crop view.

        Returns:
            torch.Tensor: Scalar distillation loss averaged over all valid view pairs.
        """
        student_out = [s / self.student_temp for s in _student_out]
        teacher_out = [
            F.softmax((t - self.center) / self.teacher_temp, dim=-1).detach()
            for t in _teacher_out
        ]

        loss = 0
        count = 0

        for t_ix, t in enumerate(teacher_out):
            for s_ix, s in enumerate(student_out):
                if t_ix == s_ix:
                    continue

                tmp_loss = torch.sum(-t * F.log_softmax(s, dim=-1), dim=-1)
                loss += tmp_loss.mean()
                count += 1

        loss /= count
        with torch.no_grad():
            teacher_entropy = sum(
                (-t * torch.log(t.clamp_min(1e-12))).sum(dim=-1).mean()
                for t in teacher_out
            ) / len(teacher_out)
            self.last_kl_div = max(0.0, float(loss.detach() - teacher_entropy))

        self.update_center(_teacher_out)

        return loss
