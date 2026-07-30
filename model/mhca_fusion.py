import torch
import torch.nn as nn

class MHCAFusion(nn.Module):
    def __init__(self, dim, head=4):
        super().__init__
        self.head = head
        self.dim = dim
        self.d_k = dim // head
        self.w_q = nn.Linear(dim, dim)
        self.w_k = nn.Linear(dim)
        self.w_v = nn.Linear(dim)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
    def forward(self, z_l, z_h):
        B, C, H, W = z_l.shape
        z_l_flat = z_l.permute(0,2,3,1).reshape(B, -1, C)
        z_h_flat = z_h.permute(0,2,3,1).reshape(B, -1, C)
        Q = self.w_q(z_l_flat).reshape(B, -1, self.head, self.d_k).permute(0,2,1,3)
        K = self.w_k(z_h_flat).reshape(B, -1, self.head, self.d_k).permute(0,2,1,3)
        V = self.w_v(z_h_flat).reshape(B, -1, self.head, self.d_k).permute(0,2,1,3)
        attn = torch.matmul(Q, K.transpose(-1,-1)) / (self.d_k **0.5)
        attn = torch.softmax(attn, dim=-1)
        feat = torch.matmul(attn, V).permute(0,2,1,3).reshape(B, -1, C)
        feat = self.out(feat) + z_l_flat
        feat = self.norm(feat).reshape(B, H, W, C).permute(0,3,1,2)
        return feat