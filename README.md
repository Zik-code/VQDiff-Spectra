# VQDiff-Spectra Official Implementation
Anonymous AAAI 2027 Submission
This repository contains the complete PyTorch code for hyperspectral image restoration framework proposed in our paper: Dual Discrete Representation Alignment and Guided Diffusion.

## Project Overview
The whole pipeline is divided into four sequential training stages as described in the paper:
1. Stage 1: Dual-domain 3D VQGAN pre-training (separate codebooks for clean / degraded HSI)
2. Stage 2: Bidirectional patch-wise cross-domain contrastive alignment
3. Stage 3: Multi-Head Cross Attention (MHCA) fusion + discrete code prediction
4. Stage 4: Exponential-schedule DDIM diffusion with degradation consistency & TV gradient guidance

## Environment Requirements
Install all dependent packages before running:
```bash
pip install torch torchvision opencv-python numpy tqdm scipy