"""
Set5 / Set14 이미지를 학습된 SRCNN에 넣었을 때 각 layer의 activation map 시각화.

- 입력      : test.py와 같은 열화 과정 (Y 채널 -> mod crop -> blur -> downsample -> bicubic upsample)
- conv1     : ReLU(conv1(x))  -> 64채널, 8x8 grid  (patch extraction)
- conv2     : ReLU(conv2(.))  -> 32채널, 4x8 grid  (non-linear mapping)
- conv3     : conv3(.)        -> 1채널 = 출력      (reconstruction)
- overview  : Bicubic 입력 | SRCNN 출력 | HR(GT) 비교 (출력 크기에 맞춰 경계 6px 제거)

저장 위치: visualization/figures/{checkpoint 이름}/activations/{dataset}/{image}/
    conv1_activations.png, conv2_activations.png, overview.png

실행 예 (visualization 폴더에서, checkpoint는 SRCNN 폴더 기준 이름만 줘도 됨):
    python activation_map.py
    python activation_map.py --checkpoint srcnn_v6_best.pth --dataset Set5
    python activation_map.py --dataset Set14 --images baboon zebra --norm global
"""

import argparse
import math
import os
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from dotenv import load_dotenv
from skimage.metrics import peak_signal_noise_ratio

SRCNN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRCNN_DIR))  # model.py, preprocess.py import용

from model import SRCNN  # noqa: E402
from preprocess import rgb_to_y, mod_crop, degrade  # noqa: E402

DATASET_ENV = {
    "Set5": "SET5_PATH",
    "Set14": "SET14_PATH",
}


def parse_args():
    parser = argparse.ArgumentParser(description="SRCNN activation map visualization")
    parser.add_argument("--checkpoint", type=str, default=str(SRCNN_DIR / "srcnn_v6_best.pth"),
                        help="학습된 모델 checkpoint 경로")
    parser.add_argument("--dataset", type=str, nargs="+", default=list(DATASET_ENV),
                        choices=list(DATASET_ENV), help="시각화할 데이터셋 (기본: Set5 Set14 모두)")
    parser.add_argument("--images", type=str, nargs="*", default=None,
                        help="특정 이미지만 (파일 이름에서 확장자 뺀 것, 예: baby butterfly)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="그림 저장 폴더 (미지정 시 visualization/figures/{checkpoint 이름}/activations)")
    parser.add_argument("--norm", type=str, default="per-channel", choices=["per-channel", "global"],
                        help="per-channel: 채널마다 min-max 정규화(공간 패턴 비교용), "
                             "global: layer 내 공통 스케일(채널 간 반응 크기 비교용)")
    parser.add_argument("--cmap", type=str, default="viridis", help="activation map colormap")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="저장 후 화면에도 띄우기")
    return parser.parse_args()


@torch.no_grad()
def forward_with_activations(model, x):
    """model.forward와 같은 순서로 계산하면서 layer별 activation을 반환."""
    x = x - model.input_mean          # zero-mean 입력 모델용 (예전 checkpoint는 input_mean = 0)
    a1 = model.relu(model.conv1(x))   # (1, 64, H-8,  W-8)
    a2 = model.relu(model.conv2(a1))  # (1, 32, H-8,  W-8)
    out = model.conv3(a2) + model.input_mean  # (1, 1,  H-12, W-12)
    return {"conv1": a1, "conv2": a2, "conv3": out}


def plot_activation_grid(acts, title, norm, cmap, ncols):
    """acts: (C, H, W) numpy array -> C개 activation map을 grid로 그린 Figure."""
    import matplotlib.pyplot as plt

    c, h, w = acts.shape
    nrows = math.ceil(c / ncols)
    cell = 1.8  # 셀 하나의 가로 길이 (inch)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * cell, nrows * cell * h / w + 0.8),
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()

    vmin, vmax = acts.min(), acts.max()  # global 모드용
    im = None
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= c:
            continue
        a = acts[i]
        if norm == "per-channel":
            rng = a.max() - a.min()
            a = (a - a.min()) / rng if rng > 0 else np.zeros_like(a)
            im = ax.imshow(a, cmap=cmap, vmin=0, vmax=1)
        else:
            im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
        dead = " (dead)" if acts[i].max() <= 0 else ""
        ax.set_title(f"{i}  μ={acts[i].mean():.3f}{dead}", fontsize=6)

    fig.suptitle(title)
    if norm == "global" and im is not None:
        fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="activation")
    return fig


def plot_overview(bicubic, sr, hr, name, psnr_bic, psnr_sr):
    """Bicubic | SRCNN | HR 비교 (모두 [0, 1] 범위, 같은 크기)."""
    import matplotlib.pyplot as plt

    h, w = hr.shape
    fig, axes = plt.subplots(1, 3, figsize=(15, 5 * h / w + 0.6))
    panels = [
        (bicubic, f"Bicubic input ({psnr_bic:.2f} dB)"),
        (sr, f"SRCNN output = conv3 ({psnr_sr:.2f} dB)"),
        (hr, "HR (GT)"),
    ]
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    fig.suptitle(name)
    fig.tight_layout()
    return fig


def print_layer_stats(name, acts):
    """acts: (C, H, W). 채널별 평균 반응과 dead 채널(항상 0) 개수 출력."""
    ch_max = acts.reshape(acts.shape[0], -1).max(axis=1)
    dead = int((ch_max <= 0).sum())
    print(f"    {name:5s} shape={tuple(acts.shape)}  mean={acts.mean():.4f}  "
          f"max={acts.max():.4f}  dead channels={dead}/{acts.shape[0]}")


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")  # 화면 없는 서버에서도 저장 가능
    import matplotlib.pyplot as plt

    load_dotenv(SRCNN_DIR / ".env")

    checkpoint = Path(args.checkpoint)
    # 현재 폴더에 없으면 SRCNN 폴더 기준으로 찾음 (visualization 폴더에서 실행해도 동작)
    if not checkpoint.exists() and (SRCNN_DIR / checkpoint).exists():
        checkpoint = SRCNN_DIR / checkpoint
    out_root = (Path(args.out_dir) if args.out_dir
                else Path(__file__).resolve().parent / "figures" / checkpoint.stem / "activations")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SRCNN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    for dataset in args.dataset:
        env_key = DATASET_ENV[dataset]
        if os.getenv(env_key) is None:
            raise EnvironmentError(f"환경 변수 {env_key} 가 .env에 설정되어 있지 않습니다.")
        image_paths = sorted(Path(os.getenv(env_key)).glob("*.png"))
        if args.images:
            image_paths = [p for p in image_paths if p.stem in args.images]
        if not image_paths:
            print(f"[{dataset}] 대상 이미지가 없습니다. 건너뜀.")
            continue

        print(f"\n=== {dataset} ({len(image_paths)} images) ===")
        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)

            # test.py와 동일한 입력 생성
            hr = mod_crop(rgb_to_y(image))
            bicubic = degrade(hr)
            x = torch.from_numpy(bicubic.astype(np.float32) / 255.0)[None, None].to(device)

            acts = forward_with_activations(model, x)
            a1 = acts["conv1"][0].cpu().numpy()        # (64, H-8, W-8)
            a2 = acts["conv2"][0].cpu().numpy()        # (32, H-8, W-8)
            sr = acts["conv3"][0, 0].cpu().numpy()     # (H-12, W-12)

            # conv3 출력 크기에 맞춰 경계 6px 제거 (test.py와 동일)
            hr_c = hr[6:-6, 6:-6].astype(np.float32) / 255.0
            bic_c = bicubic[6:-6, 6:-6].astype(np.float32) / 255.0
            sr_c = np.clip(sr, 0, 1)
            psnr_sr = peak_signal_noise_ratio(hr_c, sr_c, data_range=1.0)
            psnr_bic = peak_signal_noise_ratio(hr_c, bic_c, data_range=1.0)

            print(f"  {image_path.name}: input={hr.shape}  "
                  f"SRCNN={psnr_sr:.2f} dB  Bicubic={psnr_bic:.2f} dB")
            print_layer_stats("conv1", a1)
            print_layer_stats("conv2", a2)

            out_dir = out_root / dataset / image_path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            name = f"{dataset}/{image_path.stem}"

            fig1 = plot_activation_grid(
                a1, f"{name} - conv1 activations (ReLU, {a1.shape[0]} ch, {args.norm})",
                args.norm, args.cmap, ncols=8,
            )
            fig1.savefig(out_dir / "conv1_activations.png", dpi=args.dpi, bbox_inches="tight")

            fig2 = plot_activation_grid(
                a2, f"{name} - conv2 activations (ReLU, {a2.shape[0]} ch, {args.norm})",
                args.norm, args.cmap, ncols=8,
            )
            fig2.savefig(out_dir / "conv2_activations.png", dpi=args.dpi, bbox_inches="tight")

            fig3 = plot_overview(bic_c, sr_c, hr_c, name, psnr_bic, psnr_sr)
            fig3.savefig(out_dir / "overview.png", dpi=args.dpi, bbox_inches="tight")

            if not args.show:
                plt.close("all")  # 이미지가 많으므로 메모리 해제

    print(f"\nSaved figures to {out_root}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
