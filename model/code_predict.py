import torch
import torch.nn as nn

class CodePredictHead(nn.Module):
    def __init__(self, latent_dim, code_num):
        super().__init__
        self.trans = nn.Sequential(
            nn.Conv2d(latent_dim, latent_dim*2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(latent_dim*2, code_num, 1)
        )
    def forward(self, z_f):
        logits = self.trans(z_f)
        return logits