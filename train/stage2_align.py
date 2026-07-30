import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import HSI_Dataset
from model import HQVQ3D, LQVQ3D, PatchAlignLoss

def train_stage2(dataset_name):
    band = Config.band_dict[dataset_name]
    device = Config.device
    # Load pretrained Stage1 weights, freeze VQ decoder & codebook
    vq_h = HQVQ3D(band).to(device)
    vq_l = LQVQ3D(band).to(device)
    vq_h.load_state_dict(torch.load("ckpt/stage1_hq.pth"))
    vq_l.load_state_dict(torch.load("ckpt/stage1_lq.pth"))
    # Freeze decoder & VQ codebook, only train encoder for alignment
    for p in list(vq_h.dec.parameters()) + list(vq_h.vq.parameters()):
        p.requires_grad = False
    for p in list(vq_l.dec.parameters()) + list(vq_l.vq.parameters()):
        p.requires_grad = False
    opt = torch.optim.AdamW(list(vq_h.enc.parameters()) + list(vq_l.enc.parameters()), lr=Config.lr)
    align_loss = PatchAlignLoss()
    train_ds = HSI("./data", dataset, split="train")
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    iter_cnt = 0
    while iter_cnt < Config.stage2_iter:
        for x_gt, x_lq in train_loader:
            x_gt, x_lq = x_gt.to(device), x_lq.to(device)
            _, z_h, _, _ = vq_h(x_gt)
            _, z_l, _, _ = vq_l(x_lq)
            loss = align_loss(z_h, z_l)
            opt.zero_grad()
            loss.backward()
            opt.step()
            iter_cnt += 1
            if iter_cnt % 5000 == 0:
                torch.save(vq_h.enc.state_dict(), "ckpt/stage2_enc_h.pth")
                torch.save(vq_l.enc.state_dict(), "ckpt/stage2_enc_l.pth")
                print(f"Stage2 Iter {iter_cnt}, Align Loss:{loss.item():.4f}")