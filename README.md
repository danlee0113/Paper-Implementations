# SRCNN: PyTorch Implementation
 
A from-scratch PyTorch implementation of **SRCNN**, covering preprocessing, training, evaluation, and error analysis for ×3 single-image super-resolution.
 
> C. Dong, C. C. Loy, K. He, X. Tang. *Learning a Deep Convolutional Network for Image Super-Resolution*, ECCV 2014. Extended version: [arXiv:1501.00092](https://arxiv.org/abs/1501.00092)
 
Write-up (Korean): [velog series](https://velog.io/@danlee0113/series/%EB%85%BC%EB%AC%B8-%EA%B5%AC%ED%98%84)
 
## Results
 
Same setting as the paper: 9-1-5 network, ×3, trained on 91 images (T91).
 
| Method | Set5 PSNR | Set5 SSIM | Set14 PSNR | Set14 SSIM |
|---|---|---|---|---|
| Bicubic (paper) | 30.39 | 0.8682 | 27.54 | 0.7736 |
| Bicubic (this repo) | 30.41 | 0.8682 | 27.64 | 0.7743 |
| SRCNN 9-1-5 (paper) | 32.39 | 0.9033 | 29.00 | 0.8145 |
| **SRCNN 9-1-5 (this repo)** | **32.20** | **0.9006** | **28.94** | **0.8091** |
 
PSNR is in dB on the Y channel, using MATLAB-style Y (16–235) and bicubic downsampling. A 6 px border is removed because the network uses no padding. The paper's SRCNN averages are as listed in the [FSRCNN paper](https://arxiv.org/abs/1608.00367), Table 3.
 
## Key Findings
 
**1. Loss scaling matters more than training length.** The paper sums squared error over each patch and averages over the batch. The default `nn.MSELoss()` also divides by the 21×21 output pixels, which makes gradients 441× smaller. Matching the paper raised Set5 PSNR by 3.46 dB (27.25 → 30.71 dB, OpenCV Y).
 
**2. The Y-channel definition shifts PSNR by about 1.3 dB.** MATLAB's `rgb2ycbcr` maps Y to 16–235, while OpenCV uses 0–255. The same model scores 30.80 dB with OpenCV Y and 32.11 dB with MATLAB Y on Set5. This agrees with the theoretical offset, 20·log10(255/219) ≈ 1.32 dB.
 
**3. Subsampling must align with the upsampler.** Taking the top-left pixel of each 3×3 block shifts the image by 1 px after `cv2.resize`. Sampling the center pixel raised the Set5 bicubic baseline from 25.39 to 29.12 dB.
 
**4. Zero-centering removes dead conv1 filters but does not improve PSNR.** I suspected that non-negative inputs were causing dead filters, so I retrained with the input mean subtracted (same seed).
 
| | Dead conv1 filters (of 64) | Dead conv2 filters (of 32) | Set5 PSNR | Set14 PSNR |
|---|---|---|---|---|
| Baseline | 12 | 7 | 32.14 | 28.83 |
| Zero-centered input | 0 | 4 | 32.14 | 28.86 |
 
Dead filters were therefore not what limited performance here.
 
## Implementation Details
 
| Item | Setting |
|---|---|
| Architecture | Conv 9×9 (64) → ReLU → Conv 1×1 (32) → ReLU → Conv 5×5 (1), no padding |
| Training data | T91, 33×33 patches, stride 14 (21,884 patches) |
| Degradation (training) | Gaussian blur (5×5, σ = 1.0) → center-pixel subsampling → bicubic upsampling |
| Loss | Squared error summed over each patch, averaged over the batch |
| Optimizer | SGD, momentum 0.9, batch size 128 |
| Learning rate | 1e-4 (conv1, conv2), 1e-5 (conv3) |
| Initialization | Weights from N(0, 0.001²), zero bias |
| Stopping | Up to 3,000 epochs, early stopping on training loss (patience 50) |
 
## Usage
 
### 1. Install
 
```bash
pip install torch numpy opencv-python pillow scikit-image matplotlib python-dotenv wandb
```
 
### 2. Set the paths
 
Datasets and checkpoints are not included. Download T91, Set5, and Set14 as PNG files, then create `SRCNN/.env`:
 
```bash
T91_PATH=/path/to/T91
SET5_PATH=/path/to/Set5
SET14_PATH=/path/to/Set14
CROP_PATH=/path/to/output/input_patches
GT_PATCH_PATH=/path/to/output/gt_patches
```
 
### 3. Run
 
Run these from the `SRCNN/` folder. Remove `--no-wandb` to log to Weights & Biases.
 
```bash
# Generate training patches
python preprocess.py
 
# Train (saves srcnn_v6_best.pth and srcnn_v6_last.pth)
python train.py --exp-name srcnn_v6 --no-wandb
 
# Evaluate with the paper's protocol
python test.py --checkpoint srcnn_v6_best.pth --dataset Set5 --y-range matlab --degradation bicubic --no-wandb
python test.py --checkpoint srcnn_v6_best.pth --dataset Set14 --y-range matlab --degradation bicubic --no-wandb
```
 
Zero-centering experiment:
 
```bash
python train.py --exp-name srcnn_baseline_seed42 --seed 42 --no-wandb
python train.py --exp-name srcnn_zero_mean --seed 42 --input-mean 0.4689 --no-wandb
```
 
Visualization (figures are saved to `visualization/figures/`):
 
```bash
cd visualization
python filter_viz.py --checkpoint srcnn_v6_best.pth
python activation_map.py --checkpoint srcnn_v6_best.pth --dataset Set5
python error_map.py --checkpoint srcnn_v6_best.pth --dataset Set5
```
 
## Structure
 
```
SRCNN/
├── model.py              # SRCNN network
├── preprocess.py         # Y channel, degradation, patch extraction
├── dataset.py            # Patch pairs for training
├── train.py              # Training loop, early stopping, checkpoints
├── test.py               # PSNR / SSIM on Set5 and Set14
└── visualization/
    ├── filter_viz.py     # Learned filters
    ├── activation_map.py # Activations and dead channels
    └── error_map.py      # Where SRCNN improves on or falls behind bicubic
```
 
`RGB_to_Y.py`, `Gaussian_Blur.py`, `LR_generation.py`, `upsampling.py`, and `crop.py` are earlier step-by-step scripts, now replaced by `preprocess.py`. `evaluation.py` is replaced by `test.py`.
 
## Limitations
 
- Training is about 6.6 × 10⁷ backpropagations, against 8 × 10⁸ in the paper.
- The best checkpoint is chosen by training loss, without a separate validation set.
- The network is trained on Gaussian-blurred inputs but evaluated on bicubic-downsampled ones, following the paper.
 
