import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import HSI_Dataset
from model import HQVQ3D, LQVQ3D, MHCAFusion, CodePredictHead
from loss import CodePredLoss

def train_stage3(dataset_name):
    band = Config.band_dict[dataset_name]
    device = Config.device
    # Load aligned encoders, freeze all VQ modules
    vq_h = HQVQ3D(band).to(device)
    vq_l = LQVQ3D(band).to(device)
    vq_h.enc.load_state_dict(torch.load("ckpt/stage2_enc_h.pth"))
    vq_l.enc.load_state_dict(torch.load("ckpt/stage2_enc_l.pth"))
    for p in vq_h.parameters():
        p.requires_grad = False
    for p in vq_l.parameters():
        p.requires_grad = False
    # Init MHCA fusion + code prediction head
    mhca = MHCAFusion(Config.latent_dim).to(device)
    pred_head = CodePredictHead(Config.latent_dim, Config.codebook_size).to(device)
    opt = torch.optim.AdamW(list(mhca.parameters()) + list(pred_head.parameters()), lr=Config.lr)
    pred_loss = CodePredLoss()
    train_ds = HSI("./data", dataset, split="train")
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    iter_cnt = 0
    while iter_cnt < Config.stage3_iter:
        for x_gt, x_lq in train_loader:
            x_gt, x_lq = x_gt.to(device), x_lq.to(device)
            _, z_h, _, idx_h = vq_h(x_gt)
            _, z_l, _, _ = vq_l(x_lq)
            z_f = mhca(z_l, z_h)
            logits = pred_head(z_f)
            loss = pred_loss(logits, idx_h)
            opt.zero_grad()
            loss.backward()
            opt.step()
            iter_cnt += 1
            if iter_cnt % 5000 == 0:
                torch.save(mhca.state_dict(), "ckpt/stage3_mhca.pth")
                torch.save(pred_head.state_dict(), "ckpt/stage3_pred.pth")
                print(f"Stage3 Iter {iter_cnt}, Pred Loss:{loss.item():.4f}")