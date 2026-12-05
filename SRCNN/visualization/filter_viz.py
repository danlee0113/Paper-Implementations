"""
학습된 SRCNN의 각 layer filter 시각화.

- conv1 : 64 x 1 x 9 x 9  -> 9x9 필터 64개를 8x8 grid로 
- conv2 : 32 x 64 x 1 x 1 -> 1x1 conv라 공간 패턴이 없으므로 32x64 weight 행렬을 heatmap으로
- conv3 : 1 x 32 x 5 x 5  -> 입력 채널별 5x5 필터 32개를 4x8 grid로

실행 예 (visualization 폴더에서, checkpoint는 SRCNN 폴더 기준 이름만 줘도 됨):
    python filter_viz.py
    python filter_viz.py --checkpoint srcnn_v5_best.pth
    python filter_viz.py --checkpoint srcnn_v6_best.pth --norm global --cmap RdBu_r --show
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

SRCNN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRCNN_DIR))  # model.py import용

from model import SRCNN  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="SRCNN filter visualization")
    parser.add_argument("--checkpoint", type=str, default=str(SRCNN_DIR / "srcnn_v6_best.pth"),
                        help="학습된 모델 checkpoint 경로")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="그림 저장 폴더 (미지정 시 visualization/figures/{checkpoint 이름})")
    parser.add_argument("--norm", type=str, default="per-filter", choices=["per-filter", "global"],
                        help="per-filter: 필터마다 min-max 정규화(모양 비교용), "
                             "global: 0 중심 공통 스케일(필터 간 크기 비교용)")
    parser.add_argument("--cmap", type=str, default=None,
                        help="colormap (미지정 시 per-filter=gray, global=RdBu_r)")
    parser.add_argument("--show", action="store_true", help="저장 후 화면에도 띄우기")
    return parser.parse_args()


def plot_filter_grid(weights, title, norm, cmap, ncols, labels=None):
    """weights: (N, kH, kW) numpy array -> N개 필터를 grid로 그린 Figure."""
    import matplotlib.pyplot as plt

    n = weights.shape[0]
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 1.3 + 0.6))
    axes = np.atleast_1d(axes).ravel()

    vmax = np.abs(weights).max()  # global 모드: 0을 중앙에 두는 대칭 스케일

    im = None
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i >= n:
            continue
        w = weights[i]
        if norm == "per-filter":
            w = (w - w.min()) / (w.max() - w.min() + 1e-12)
            im = ax.imshow(w, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        else:
            im = ax.imshow(w, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(labels[i] if labels else str(i), fontsize=7)

    fig.suptitle(title)
    if norm == "global" and im is not None:
        fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="weight")
    return fig


def plot_conv2(weights, cmap):
    """conv2 weight (32, 64) -> heatmap. 행 = 출력 채널, 열 = conv1 출력(입력) 채널."""
    import matplotlib.pyplot as plt

    vmax = np.abs(weights).max()
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(weights, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_xlabel("input channel (conv1 filter index)")
    ax.set_ylabel("output channel")
    ax.set_title(f"conv2 weights {weights.shape[0]}x{weights.shape[1]} (1x1 conv)")
    fig.colorbar(im, ax=ax, label="weight")
    fig.tight_layout()
    return fig


def print_stats(name, w):
    print(f"{name:6s} shape={tuple(w.shape)}  mean={w.mean():+.5f}  std={w.std():.5f}  "
          f"min={w.min():+.5f}  max={w.max():+.5f}")


def main():
    args = parse_args()
    if not args.show:
        matplotlib.use("Agg")  # 화면 없는 서버에서도 저장 가능
    import matplotlib.pyplot as plt

    checkpoint = Path(args.checkpoint)
    # 현재 폴더에 없으면 SRCNN 폴더 기준으로 찾음 (visualization 폴더에서 실행해도 동작)
    if not checkpoint.exists() and (SRCNN_DIR / checkpoint).exists():
        checkpoint = SRCNN_DIR / checkpoint
    out_dir = Path(args.out_dir) if args.out_dir else Path(__file__).resolve().parent / "figures" / checkpoint.stem

    grid_cmap = args.cmap or ("gray" if args.norm == "per-filter" else "RdBu_r")
    heat_cmap = args.cmap or "RdBu_r"  # conv2는 부호가 중요하므로 항상 0 중심 diverging

    model = SRCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)  # checkpoint 로드 성공 후에 생성

    w1 = model.conv1.weight.detach().cpu().numpy()  # (64, 1, 9, 9)
    w2 = model.conv2.weight.detach().cpu().numpy()  # (32, 64, 1, 1)
    w3 = model.conv3.weight.detach().cpu().numpy()  # (1, 32, 5, 5)

    for name, w in [("conv1", w1), ("conv2", w2), ("conv3", w3)]:
        print_stats(name, w)

    # conv1: 출력 채널별 9x9 필터
    fig1 = plot_filter_grid(
        w1[:, 0], f"conv1 filters ({w1.shape[0]} x {w1.shape[2]}x{w1.shape[3]}, {args.norm})",
        args.norm, grid_cmap, ncols=8,
    )
    fig1.savefig(out_dir / "conv1_filters.png", dpi=150, bbox_inches="tight")

    # conv2: 1x1 conv -> 행렬 heatmap
    fig2 = plot_conv2(w2[:, :, 0, 0], heat_cmap)
    fig2.savefig(out_dir / "conv2_weights.png", dpi=150, bbox_inches="tight")

    # conv3: 출력 1채널, 입력 채널별 5x5 필터
    fig3 = plot_filter_grid(
        w3[0], f"conv3 filters (per input channel, {w3.shape[1]} x {w3.shape[2]}x{w3.shape[3]}, {args.norm})",
        args.norm, grid_cmap, ncols=8, labels=[f"in {i}" for i in range(w3.shape[1])],
    )
    fig3.savefig(out_dir / "conv3_filters.png", dpi=150, bbox_inches="tight")

    print(f"Saved figures to {out_dir}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
