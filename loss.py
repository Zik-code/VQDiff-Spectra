import torch
import torch.nn as nn
import torch.nn.functional as F
from model import PatchAlignLoss

class VQLoss(nn.Module):
    def __init__(self):
        super().__init__
        self.l1 = nn.L1Loss()
    def forward(self, x_rec, x_gt, loss_commit):
        loss_rec = self.l1(x_rec, x_gt)
        total = loss_rec + Config.beta_commit * loss_commit
        return total, loss_rec

class AlignLossWrapper(PatchAlignLoss):
    pass

class CodePredLoss(nn.CrossEntropyLoss):
    pass