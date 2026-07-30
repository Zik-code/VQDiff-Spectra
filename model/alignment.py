import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchAlignLoss(nn.Module):
    def __init__(self, patch_size=16):
        super().__init__
        self.ps = patch_size
    def forward(self, z_h, z_l):
        B, C, H, W = z_h.shape
        # 分块提取patch
        p_h = F.unfold(z_h, kernel_size=self.ps, stride=self.ps).permute(0,2,1)
        p_l = F.unfold(z_l, kernel_size=self.ps, stride=self.ps).permute(0,2,1)
        # 余弦相似度矩阵
        sim = torch.matmul(F.normalize(p_h, dim=-1), F.normalize(p_l, dim=-1).T)
        soft_sim = F.softmax(sim, dim=-1)
        # 双向交叉熵
        ce_h = -torch.mean(torch.log(torch.diag(soft_sim) + 1e-8))
        ce_l = -torch.mean(torch.log(torch.diag(soft_sim.T) + 1e-8))
        return ce_h + ce_l