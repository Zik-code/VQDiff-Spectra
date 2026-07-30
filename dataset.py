import torch
import torch.nn as nn
import torch.utils.data as data
import numpy as np
import cv2
from config import Config

class CompositeDegradation(nn.Module):
    def __init__(self):
        super().__init__
        self.r = Config.down_r
        self.sigma = Config.sigma_blur
        # 高斯模糊核
        k_size = int(2 * self.sigma + 1)
        if k_size % 2 == 0:
            k_size += 1
        gauss_1d = cv2.getGaussianKernel(k_size, self.sigma)
        gauss_2d = np.outer(gauss_1d, gauss_1d)
        self.blur_kernel = torch.from_numpy(gauss_2d).float().unsqueeze(0).unsqueeze(0)

    def forward(self, x, noise_var):
        B, C, H, W = x.shape
        # 逐波段卷积模糊
        blur_k = self.blur_kernel.repeat(C, 1, 1, 1).to(x.device)
        x_blur = nn.functional.conv2d(x, blur_k, padding=blur_k.shape[-1]//2, groups=C)
        # 下采样
        x_down = x_blur[:, :, ::self.r, ::self.r]
        # 高斯噪声
        noise = torch.randn_like(x_down) * np.sqrt(noise_var / 255.0)
        y = x_down + noise
        # 双三次上采样恢复尺寸
        y_up = nn.functional.interpolate(y, size=(H, W), mode="bicubic", align_corners=False)
        return torch.clamp(y_up, 0.0, 1.0)

class HSI_Dataset(data.Dataset):
    def __init__(self, data_root, dataset_name, split="train"):
        self.root = data_root
        self.name = dataset_name
        self.split = split
        self.degrad = CompositeDegrad()
        # 加载数据逻辑省略，返回归一化[0,1]干净高光谱 (C, H, W)
        self.data_list = self._load_data()

    def _load_data(self):
        data_list = []
        if self.name == "CAVE":
            total_scene = 32
            train_num = 20
        elif self.name == "PaviaU":
            pass
        elif self.name == "Chikusei":
            pass
        return data_list

    def __getitem__(self, idx):
        x_gt = self.data_list[idx]  # C, H, W
        noise_var = np.random.choice(Config.noise_var_list)
        x_lq = self.degrad(x_gt.unsqueeze(0), noise_var).squeeze(0)
        return x_gt, x_lq

    def __len__(self):
        return len(self.data_list)