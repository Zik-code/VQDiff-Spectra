import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config

class VectorQuantizer3D(nn.Module):
    def __init__(self, dim, num_code):
        super().__init__
        self.dim = dim
        self.num_code = num_code
        self.codebook = nn.Embedding(num_code, dim)
        self.codebook.weight.data.uniform_(-1.0/num_code, 1.0/num_code)

    def forward(self, z):
        B, D, H, W = z.shape
        z_flat = z.permute(0,2,3,1).reshape(-1, self.dim)
        dist = torch.sum(z_flat **2, dim=1, keepdim=True) + torch.sum(self.codebook.weight**2, dim=1) - 2 * torch.matmul(z_flat, self.codebook.weight.T)
        idx = torch.argmin(dist, dim=1)
        z_q = self.codebook[idx].reshape(B, H, W, self.dim).permute(0,3,1,2)
        # 直通估计器
        z_q_st = z + (z_q - z).detach()
        commit_loss = torch.mean((z_q.detach() - z) ** 2)
        return z_q_st, idx.reshape(B, H, W), commit_loss

class Encoder3D(nn.Module):
    def __init__(self, in_band, latent_dim):
        super().__init__
        self.net = nn.Sequential(
            nn.Conv3d(in_band, 64, (3,3,3), stride=(1,2,2), padding=1),
            nn.GELU(),
            nn.Conv3d(64, 128, (3,3,3), stride=(1,2,2), padding=1),
            nn.GELU(),
            nn.Conv3d(128, latent_dim, (1,1,1))
        )
    def forward(self, x):
        return self.net(x.unsqueeze(2))[:, :, 0, :, :]

class Decoder3D(nn.Module):
    def __init__(self, out_band, latent_dim):
        super().__init__
        self.net = nn.Sequential(
            nn.ConvTranspose3d(latent_dim, 128, (1,2,2), stride=(1,2,2), padding=0),
            nn.GELU(),
            nn.ConvTranspose3d(128, 64, (1,2,2), stride=(1,2,2), padding=0),
            nn.GELU(),
            nn.Conv3d(64, out_band, (3,3,3), padding=1)
        )
    def forward(self, z_q):
        return self.net(z_q.unsqueeze(2))[:, :, 0, :, :]

class HQVQ3D(nn.Module):
    def __init__(self, band):
        super().__init__
        self.enc = Encoder3D(band, Config.latent_dim)
        self.vq = VectorQuantizer3D(Config.latent_dim, Config.codebook_size)
        self.dec = Decoder3D(band, Config.latent_dim)
    def forward(self, x_h):
        z_h = self.enc(x_h)
        z_h_q, idx_h, loss_commit = self.vq(z_h)
        x_rec = self.dec(z_h_q)
        return x_rec, z_h, z_h_q, idx_h, loss_commit

class LQVQ3D(nn.Module):
    def __init__(self, band):
        super().__init__
        self.enc = Encoder3D(band, Config.latent_dim)
        self.vq = VectorQuantizer3D(Config.latent_dim, Config.codebook_size)
        self.dec = Decoder3D(band, Config.latent_dim)
    def forward(self, x_l):
        z_l = self.enc(x_l)
        z_l_q, idx_l, loss_commit = self.vq(z_l)
        x_rec = self.dec(z_l_q)
        return x_rec, z_l, z_l_q, idx_l, loss_commit