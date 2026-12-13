import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from configs.config_models import ConfigDINO, ConfigTrain


class DINO_Loss(nn.Module):
    def __init__(self, config: ConfigDINO, train_config: ConfigTrain, out_dim: int):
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
                np.ones(max(0, train_config.epochs - train_config.warmup_epochs))
                * config.teacher_temp_end,
            )
        )
        self.student_temp = config.student_temp
        self.center_momentum = config.center_momentum

        self.register_buffer("center", torch.zeros(1, self.out_dim))
        self.last_kl_div: float = 0.0

    @torch.no_grad()
    def update_center(self, teacher_out):
        batch_center = torch.cat(teacher_out).mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (
            1 - self.center_momentum
        )

    def update_teacher_temp(self, epoch):
        self.teacher_temp = self.teacher_temp_schedule[epoch]

    def forward(self, _student_out, _teacher_out):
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
