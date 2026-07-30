import argparse
from train.stage1_vq import train_stage1
from train.stage2_align import train_stage2
from train.stage3_fuse import train_stage3
from train.stage4_diff import train_stage4
from evaluate import inference

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, required=True, help="1/2/3/4/train_all/eval")
    parser.add_argument("--dataset", type=str, default="Chikusei")
    args = parser.parse()
    band_map = {"CAVE":31, "PaviaU":103, "Chikusei":128}
    band = band_map[args.dataset]
    if args.stage == 1:
        train_stage1(band)
    elif args.stage == 2:
        train_stage2(band)
    elif args.stage == 3:
        train_stage3(band)
    elif args.stage == 4:
        train_stage4(band)
    elif args.stage == "eval":
        inference(band)