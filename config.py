import torch

class Config:
    # 基础设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    # 数据集
    patch_size = 256
    bands_cave = 31
    bands_pavia = 103
    bands_chik = 128
    # 退化参数
    down_r = 4
    sigma_blur = 0.75 * down_r + 0.8
    noise_var_list = [10, 30, 50]
    # VQ超参
    latent_dim = 16
    codebook_size = 1024
    beta_commit = 0.25
    # 训练超参
    lr = 1e-4
    optimizer = "AdamW"
    # 扩散模型
    T = 100
    infer_T = 20
    lambda_guide = 0.1
    beta_tv = 0.01
    s_start = 1.0
    s_end = 0.1
    # 训练迭代
    stage1_iter = 200000
    stage2_iter = 50000
    stage3_iter = 100000
    stage4_iter = 150000
    # 评估
    metric_names = ["PSNR", "SSIM", "SAM", "RMSE"]