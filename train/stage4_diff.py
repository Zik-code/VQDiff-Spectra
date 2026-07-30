import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import HSI_Dataset
from model import HQVQ3D, LQVQ3D, MHCAFusion, CodePredictHead, ExponentialDDIM

def train_stage4(dataset_name):
    band = Config.band_dict[dataset_name]
    device = Config.device
    # Load frozen feature extraction branches
    vq_h = HQVQ3D(band).to(device).eval()
    vq_l = LQVQ3D(band).to(device).eval()
    vq_h.enc.load_state_dict(torch.load("ckpt/stage2_enc_h.pth"))
    vq_l.enc.load_state_dict(torch.load("ckpt/stage2_enc_l.pth"))
    mhca = MHCAFusion(Config.latent_dim).to(device).eval()
    mhca.load_state_dict(torch.load("ckpt/stage3_mhca.pth"))
    # Train DDIM diffusion UNet
    ddim = ExponentialDDIM(band, Config.latent_dim).to(device)
    opt = torch.optim.AdamW(ddim.parameters(), lr=Config.lr)
    train_ds = HSI("./data", dataset, split="train")
    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
    iter_cnt = 0
    while iter_cnt < Config.stage4_iter:
        for x_gt, x_lq in train_loader:
            x_gt, x_lq = x_gt.to(device), x_lq.to(device)
            # Get fixed conditional latent Z_f^A
            with torch.no_grad():
                _, z_h, _, _ = vq_h(x_gt)
                _, z_l, _, _ = vq_l(x_lq)
                z_f = mhca(z_l, z_h)
            # Random diffusion timestep
            t = torch.randint(1, Config.T, (x_gt.shape[0],), device=device)
            xt, eps_true = ddim.forward_diffusion(x_gt, t)
            eps_pred = ddim.unet(xt.unsqueeze(2), None, z_f)
            loss = torch.mean((eps_pred - eps_true.unsqueeze(2)) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            iter_cnt += 1
            if iter_cnt % 10000 == 0:
                torch.save(ddim.state_dict(), "ckpt/stage4_ddim.pth")
                print(f"Stage4 Iter {iter_cnt}, Diff Loss:{loss.item():.4f}")