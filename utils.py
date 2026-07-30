import torch
import torch.nn.functional as F
import numpy as np

def calculate_psnr(img, gt, max_val=255.0):
    """PSNR [dB], input normalized [0,1]"""
    mse = torch.mean((img - gt) ** 2)
    if mse < 1e-10:
        return 100.0
    return 10 * torch.log10((max_val ** 2) / mse)

def calculate_ssim(img, gt):
    """Band-wise average SSIM"""
    B, C, H, W = img.shape
    ssim_sum = 0.0
    for b in range(C):
        x = img[:,b:b+1,:,:]
        y = gt[:,b:b+1,:,:]
        mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
        mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
        mu_x2, mu_y2 = mu_x**2, mu_y**2
        mu_xy = mu_x * mu_y
        sigma_x2 = F.avg_pool2d(x*x,11,1,5) - mu_x2
        sigma_y2 = F.avg_pool2d(y*y,11,5) - mu_y2
        sigma_xy = F.avg_pool2d(x*y,11,1,5) - mu_xy
        c1 = (0.01*1.0)**2
        c2 = (0.03*1.0)**2
        ssim_b = ((2*mu_xy + c1)*(2*sigma_xy + c2)) / ((mu_x2+mu_y2+c1)*(sigma_x2+sigma_y2))
        ssim_sum += torch.mean(ssim_b)
    return ssim_sum / C

def calculate_sam(img, gt):
    """Spectral Angle Mapper, average over all pixels"""
    B, C, H, W = img.shape
    img = img.permute(0,2,3,1).reshape(-1, C)
    gt = gt.permute(0,2,3,1).reshape(-1, C)
    dot = torch.sum(img * gt, dim=-1)
    norm_i = torch.norm(img, dim=-1)
    norm_g = torch.norm(gt, dim=-1)
    cos_theta = torch.clamp(dot/(norm_i*norm_g + 1e-8), -1.0, 1.0)
    sam = torch.mean(torch.arccos(cos_theta))
    return sam

def calculate_rmse(img, gt):
    return torch.sqrt(torch.mean((img - gt) ** 2))