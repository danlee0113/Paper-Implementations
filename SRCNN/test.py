
from pathlib import Path
import cv2
import numpy as np
import torch
from dotenv import load_dotenv
import os
import argparse

import wandb

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from model import SRCNN


load_dotenv()

# 데이터셋 이름 -> .env 경로 변수
DATASET_ENV = {
    "Set5": "SET5_PATH",
    "Set14": "SET14_PATH",
}


def parse_args():
    parser = argparse.ArgumentParser(description="SRCNN evaluation")
    parser.add_argument("--checkpoint", type=str, default="srcnn_v6_best.pth", help="평가할 모델 checkpoint 경로")
    parser.add_argument("--dataset", type=str, default="Set5", choices=list(DATASET_ENV), help="평가 데이터셋 (경로는 .env에서 읽음)")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--blur-sigma", type=float, default=1.0, help="Gaussian blur sigma (학습 때와 동일해야 함)")
    parser.add_argument("--blur-ksize", type=int, default=5, help="Gaussian blur kernel size (홀수)")
    parser.add_argument("--y-range", type=str, default="opencv", choices=["opencv", "matlab"],
                        help="Y 채널 변환 방식. opencv: Y ∈ [0, 255] (학습과 동일), "
                             "matlab: MATLAB rgb2ycbcr, Y ∈ [16, 235] (논문 평가 코드와 동일, PSNR이 약 1.3 dB 높게 나옴)")
    parser.add_argument("--degradation", type=str, default="gaussian", choices=["gaussian", "bicubic"],
                        help="테스트 LR 생성 방식. gaussian: 학습과 같은 Gaussian blur -> 중앙 픽셀 샘플링 -> cv2 bicubic 업샘플. "
                             "bicubic: MATLAB imresize(bicubic, anti-aliasing)로 1/scale 축소 -> 다시 확대 (논문 Table 2, 3 평가 방식)")
    parser.add_argument("--exp-name", type=str, default=None, help="wandb run name (미지정 시 '{checkpoint 이름}-{dataset}')")
    parser.add_argument("--wandb-project", type=str, default="SRCNN")
    parser.add_argument("--no-wandb", action="store_true", help="wandb 로깅 끄기")
    return parser.parse_args()


def to_image(tensor):
    """Convert normalized tensor to uint8 image."""
    return (
        tensor.detach()
        .clamp(0, 1)
        .squeeze()
        .cpu()
        .numpy() * 255
    ).astype(np.uint8)


def to_y(image_bgr, y_range):
    """BGR uint8 이미지 -> Y 채널 uint8.

    opencv: Y = 0.299R + 0.587G + 0.114B, 범위 [0, 255] (학습 데이터와 같은 방식)
    matlab: MATLAB rgb2ycbcr (BT.601 studio range), 범위 [16, 235].
            SRCNN 공식 평가 코드가 쓰는 방식. uint8 입력이면 MATLAB도 결과를 반올림해 uint8로 돌려줌.
    """
    if y_range == "opencv":
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]

    b, g, r = [image_bgr[:, :, i].astype(np.float64) for i in range(3)]
    y = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def _cubic(x):
    """MATLAB imresize의 bicubic 커널 (a = -0.5)."""
    ax = np.abs(x)
    ax2, ax3 = ax ** 2, ax ** 3
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _resize_weights(in_len, out_len, scale):
    """한 축에 대한 MATLAB imresize 가중치 행렬 (out_len x in_len).
    축소(scale < 1)일 때는 커널을 1/scale배 넓혀 anti-aliasing을 함 (MATLAB 기본 동작)."""
    kernel_width = 4.0
    if scale < 1:
        kernel = lambda x: scale * _cubic(scale * x)
        kernel_width /= scale
    else:
        kernel = _cubic
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1 - 1 / scale)               # 출력 픽셀 중심의 입력 좌표 (1-based)
    left = np.floor(u - kernel_width / 2)
    taps = int(np.ceil(kernel_width)) + 2
    idx = left[:, None] + np.arange(taps)[None, :]       # (out_len, taps), 1-based
    weights = kernel(u[:, None] - idx)
    weights /= weights.sum(axis=1, keepdims=True)
    idx = np.clip(idx, 1, in_len).astype(int) - 1        # 경계는 replicate
    mat = np.zeros((out_len, in_len))
    for t in range(taps):
        np.add.at(mat, (np.arange(out_len), idx[:, t]), weights[:, t])
    return mat


def imresize_matlab(image, scale):
    """MATLAB imresize(image, scale, 'bicubic')와 같은 결과 (uint8 입력 -> 반올림한 uint8 출력)."""
    h, w = image.shape
    out_h, out_w = int(np.ceil(h * scale)), int(np.ceil(w * scale))
    rows = _resize_weights(h, out_h, scale)
    cols = _resize_weights(w, out_w, scale)
    out = rows @ image.astype(np.float64) @ cols.T
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def main():
    args = parse_args()

    scale = args.scale
    dataset = args.dataset
    checkpoint = Path(args.checkpoint)
    blur_ksize = (args.blur_ksize, args.blur_ksize)

    env_key = DATASET_ENV[dataset]
    if os.getenv(env_key) is None:
        raise ValueError(f"{env_key} is not set in .env")
    data_dir = Path(os.getenv(env_key))

    run_name = args.exp_name or (f"{checkpoint.stem}-{dataset}"
                                 + ("-matlabY" if args.y_range == "matlab" else "")
                                 + ("-bicubicLR" if args.degradation == "bicubic" else ""))

    wandb.init(
        project=args.wandb_project,
        name=run_name,
        job_type="evaluation",
        mode="disabled" if args.no_wandb else "online",
        config={
            **vars(args),
            "model": "SRCNN",
        }
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load trained model
    model = SRCNN().to(device)
    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )
    )
    model.eval()

    psnr_scores = []
    ssim_scores = []

    bicubic_psnr_scores = []
    bicubic_ssim_scores = []

    image_paths = sorted(data_dir.glob("*.png"))

    if not image_paths:
        raise ValueError(f"No PNG images found in {dataset} directory: {data_dir}")

    # Store image comparison results
    comparison_images = []

    for image_path in image_paths:

        # Load HR image
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)

        # BGR -> Y
        y = to_y(image, args.y_range)

        # Make dimensions divisible by scale
        h, w = y.shape
        h = (h // scale) * scale
        w = (w // scale) * scale
        hr = y[:h, :w]

        if args.degradation == "bicubic":
            # 논문 Table 2, 3 평가 방식: MATLAB imresize bicubic으로 축소 후 다시 확대
            lr = imresize_matlab(imresize_matlab(hr, 1 / scale), scale)
        else:
            # Same degradation as training
            blurred = cv2.GaussianBlur(
                hr, blur_ksize, sigmaX=args.blur_sigma
            )

            # 블록 중앙 픽셀 샘플링 (cv2.resize 좌표 기준과 맞춤, preprocess.downsample과 동일)
            offset = scale // 2
            lr_small = blurred[offset::scale, offset::scale]

            lr = cv2.resize(
                lr_small,
                (w, h),
                interpolation=cv2.INTER_CUBIC
            )

        # Convert to tensor
        lr_tensor = torch.from_numpy(
            lr.astype(np.float32) / 255.0
        )[None, None].to(device)

        hr_tensor = torch.from_numpy(
            hr.astype(np.float32) / 255.0
        )[None, None].to(device)

        # SRCNN inference
        with torch.no_grad():
            sr_tensor = model(lr_tensor)

        # Crop HR and Bicubic to match SRCNN output
        # 33x33 -> 21x21
        bicubic_tensor = lr_tensor[:, :, 6:-6, 6:-6]
        hr_crop = hr_tensor[:, :, 6:-6, 6:-6]

        # Convert to NumPy
        sr_np = sr_tensor.squeeze().cpu().numpy()
        bicubic_np = bicubic_tensor.squeeze().cpu().numpy()
        hr_np = hr_crop.squeeze().cpu().numpy()

        # SRCNN evaluation
        psnr = peak_signal_noise_ratio(
            hr_np, sr_np, data_range=1.0
        )

        ssim = structural_similarity(
            hr_np, sr_np, data_range=1.0
        )

        psnr_scores.append(psnr)
        ssim_scores.append(ssim)

        # Bicubic evaluation
        bicubic_psnr = peak_signal_noise_ratio(
            hr_np, bicubic_np, data_range=1.0
        )

        bicubic_ssim = structural_similarity(
            hr_np, bicubic_np, data_range=1.0
        )

        bicubic_psnr_scores.append(bicubic_psnr)
        bicubic_ssim_scores.append(bicubic_ssim)

        print(
            f"{image_path.name}: "
            f"SRCNN PSNR={psnr:.2f}, "
            f"Bicubic PSNR={bicubic_psnr:.2f}"
        )

        # Log metrics for each image
        wandb.log({
            f"{dataset}/{image_path.stem}/srcnn_psnr": psnr,
            f"{dataset}/{image_path.stem}/srcnn_ssim": ssim,
            f"{dataset}/{image_path.stem}/bicubic_psnr": bicubic_psnr,
            f"{dataset}/{image_path.stem}/bicubic_ssim": bicubic_ssim
        })

        # Prepare visualization
        comparison = np.concatenate(
            [
                to_image(bicubic_tensor),
                to_image(sr_tensor),
                to_image(hr_crop)
            ],
            axis=1
        )

        comparison_images.append(
            wandb.Image(
                comparison,
                caption=(
                    f"{image_path.stem} | "
                    f"Left: Bicubic | "
                    f"Middle: SRCNN | "
                    f"Right: HR | "
                    f"PSNR: {psnr:.2f} dB"
                )
            )
        )

    # Calculate average metrics
    avg_psnr = np.mean(psnr_scores)
    avg_ssim = np.mean(ssim_scores)

    avg_bicubic_psnr = np.mean(bicubic_psnr_scores)
    avg_bicubic_ssim = np.mean(bicubic_ssim_scores)

    psnr_improvement = avg_psnr - avg_bicubic_psnr

    print(f"\n===== {dataset} Results =====")

    print(
        f"SRCNN - PSNR: {avg_psnr:.2f} dB, "
        f"SSIM: {avg_ssim:.4f}"
    )

    print(
        f"Bicubic - PSNR: {avg_bicubic_psnr:.2f} dB, "
        f"SSIM: {avg_bicubic_ssim:.4f}"
    )

    print(
        f"PSNR Improvement: "
        f"{psnr_improvement:+.2f} dB"
    )

    # Log average metrics and images
    wandb.log({
        f"{dataset}/average/srcnn_psnr": avg_psnr,
        f"{dataset}/average/srcnn_ssim": avg_ssim,
        f"{dataset}/average/bicubic_psnr": avg_bicubic_psnr,
        f"{dataset}/average/bicubic_ssim": avg_bicubic_ssim,
        f"{dataset}/average/psnr_improvement": psnr_improvement,
        f"{dataset}/comparison_images": comparison_images
    })

    wandb.finish()


if __name__ == "__main__":
    main()
