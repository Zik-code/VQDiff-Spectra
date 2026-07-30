import torch
from torch.utils.data import DataLoader
from config import Config
from dataset import HSI_Dataset
from model import HQVQ3D, LQVQ3D
from loss import VQLoss

def train_stage1(bands):
    device = Config.device
    train_ds = HSI("./data", bands, "train")
    train_loader = DataLoader(train_ds, batch=4, shuffle=True)
    vq_h = HQVQ3D(bands).to(device)
    vq_l = LQVQ3D(bands).to(device)
    opt_h = torch.optim.AdamW(vq_h.parameters(), lr=Config.lr)
    opt_l = torch.optim.AdamW(vq_l.parameters(), lr=Config.lr)
    loss_fn = VQLoss()
    iter_cnt = 0
    while iter_cnt < Config.stage1_iter:
        for x_gt, x_lq in train_loader:
            x_gt, x_lq = x_gt.to(device), x_lq.to(device)
            # 干净分支
            xh_rec, zh, zh_q, idxh, lc_h = vq_h(x_gt)
            loss_h, _ = loss_fn(xh_rec, x_gt, lc_h)
            opt_h.zero_grad()
            loss_h.backward()
            opt_h.step()
            # 退化分支
            xl_rec, zl, zl_q, idxl, lc_l = vq_l(x_lq)
            loss_l, _ = loss_fn(xl_rec, x_lq, lc_l)
            opt_l.zero_grad()
            loss_l.backward()
            opt_l.step()
            iter_cnt += 1
            if iter_cnt % 5000 == 0:
                torch.save(vq_h.state_dict(), "ckpt/stage1_hq.pth")
                torch.save(vq_l.state_dict(), "ckpt/stage1_lq.pth")