import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import HSI_Dataset
from model import HQVQ3D, LQVQ3D, MHCAFusion, ExponentialDDIM
from utils import calculate_psnr, calculate_ssim, calculate_sam, calculate_rmse

def inference(dataset_name):
    band = Config.band_dict[dataset_name]
    device = Config.device
    # Load all pre-trained modules
    vq_l = LQVQ3D(band).to(device).eval()
    vq_l.enc.load_state_dict(torch.load("ckpt/stage2_enc_l.pth"))
    mhca = MHCAFusion(Config.latent_dim).to(device).eval()
    mhca.load_state_dict(torch.load("ckpt/stage3_mhca.pth"))
    ddim = ExponentialDDIM(band, Config.latent_dim).to(device).eval()
    ddim.load_state_dict(torch.load("ckpt/stage4_ddim.pth"))
    test_ds = HSI("./data", dataset, split="test")
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    total_psnr, total_ssim, total_sam, total_rmse = 0.0,0.0,0.0,0
    sample_num = len(test_loader)
    with torch.no_grad():
        for x_gt, x_lq in test_loader:
            x_gt, x_lq = x_gt.to(device), x_lq.to(device)
            _, z_l, _, _ = vq_l(x_lq)
            # Zero clean latent for inference, only use LQ branch
            z_f = mhca(z_l, torch.zeros_like(z_l))
            xt = torch.randn_like(x_gt).unsqueeze(2)
            # DDIM accelerated inference loop
            for t in range(Config.T_infer, 0, -1):
                t_tensor = torch.full((1,), t, device=device)
                xt = ddim.reverse_step(xt, t_tensor, z_f, x_lq, np.random.choice(Config.noise_var_list))
            x_rec = xt.squeeze(2)
            # Metrics
            psnr = calculate_psnr(x_rec, x_gt)
            ssim = calculate_ssim(x_rec, x_gt)
            sam = calculate_sam(x_rec, x_gt)
            rmse = calculate_rmse(x_rec)
            total_psnr += psnr.item()
            total_ssim += ssim.item()
            total_sam += sam.item()
            total_rmse += rmse.item()
    # Print average results for latex table
    print(f"Average PSNR:{total_psnr/sample_num:.2f}")
    print(f"Average SSIM:{total_ssim:.4f}")
    print(f"Average SAM:{total_sam:.4f}")
    print(f"Average RMSE:{total_rmse:.4f}")