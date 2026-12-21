"""
Set5 / Set14 이미지에서 SRCNN이 "어디서" 틀리는지 error map으로 확인.

- |Bicubic − HR|               : bicubic 입력의 오차
- |SR − HR|                    : SRCNN 출력의 오차 (클수록 SRCNN이 못 맞춘 위치)
- |Bicubic − HR| − |SR − HR|   : 픽셀별 개선량
                                  양수(파랑) = SRCNN이 bicubic보다 나아짐
                                  음수(빨강) = SRCNN이 오히려 나빠짐 (ringing 등)

추가로 HR의 gradient 크기(Sobel)로 픽셀을 나눠서
"edge에서는 좋아졌는데 평탄/texture 영역에서는 그대로다" 같은 패턴을 숫자/그래프로 확인.
    flat : gradient 하위 50%
    mid  : gradient 50% ~ 90%   (대체로 texture)
    edge : gradient 상위 10%

오차는 모두 0~255 밝기 단위로 표시 (Y 채널).
입력 생성과 crop은 test.py / activation_map.py와 동일 (경계 6px 제거).

저장 위치: visualization/figures/{checkpoint 이름}/error_maps/{dataset}/{image}/
    error_maps.png         : Bicubic | SRCNN | HR  /  |Bic−HR| | |SR−HR| | 개선량
    error_vs_gradient.png  : gradient 구간별 평균 오차(Bicubic vs SRCNN) + 영역별 개선/악화 비율

실행 예 (visualization 폴더에서, checkpoint는 SRCNN 폴더 기준 이름만 줘도 됨):
    python error_map.py
    python error_map.py --checkpoint srcnn_v6_best.pth --dataset Set5
    python error_map.py --dataset Set14 --images baboon zebra --err-vmax 40
"""

import argparse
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

BORDER = 6           # SRCNN (9-1-5, padding 0) 출력이 입력보다 사방 6px 작음
REGIONS = ("flat", "mid", "edge")
EQUAL_TOL = 0.5      # |개선량| < 0.5 (밝기 단위)이면 "차이 없음"으로 봄


def parse_args():
    parser = argparse.ArgumentParser(description="SRCNN error map visualization")
    parser.add_argument("--checkpoint", type=str, default=str(SRCNN_DIR / "srcnn_v6_best.pth"),
                        help="학습된 모델 checkpoint 경로")
    parser.add_argument("--dataset", type=str, nargs="+", default=list(DATASET_ENV),
                        choices=list(DATASET_ENV), help="시각화할 데이터셋 (기본: Set5 Set14 모두)")
    parser.add_argument("--images", type=str, nargs="*", default=None,
                        help="특정 이미지만 (파일 이름에서 확장자 뺀 것, 예: baby butterfly)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="그림 저장 폴더 (미지정 시 visualization/figures/{checkpoint 이름}/error_maps)")
    parser.add_argument("--err-vmax", type=float, default=None,
                        help="|오차| map의 색 상한 (밝기 단위). 미지정 시 이미지마다 |Bic−HR|의 99 percentile. "
                             "두 오차 map은 항상 같은 스케일을 씀")
    parser.add_argument("--diff-vmax", type=float, default=None,
                        help="개선량 map의 색 범위 ±값. 미지정 시 이미지마다 |개선량|의 99 percentile")
    parser.add_argument("--edge-pct", type=float, nargs=2, default=[50.0, 90.0], metavar=("LOW", "HIGH"),
                        help="flat/mid/edge를 나누는 HR gradient percentile (기본: 50 90)")
    parser.add_argument("--bins", type=int, default=20, help="error vs gradient 그래프의 구간 수")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="저장 후 화면에도 띄우기")
    return parser.parse_args()


def gradient_magnitude(img):
    """Sobel gradient 크기. img: float (밝기 단위)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def region_masks(grad, low_pct, high_pct):
    lo, hi = np.percentile(grad, [low_pct, high_pct])
    return {
        "flat": grad < lo,
        "mid": (grad >= lo) & (grad < hi),
        "edge": grad >= hi,
    }


def region_stats(err_bic, err_sr, masks):
    """영역별 평균 오차와 개선/악화 픽셀 비율."""
    diff = err_bic - err_sr
    stats = {}
    for name, m in [("all", np.ones_like(diff, dtype=bool)), *masks.items()]:
        d = diff[m]
        stats[name] = {
            "n": int(m.sum()),
            "mae_bic": float(err_bic[m].mean()),
            "mae_sr": float(err_sr[m].mean()),
            "better": float((d > EQUAL_TOL).mean() * 100),
            "worse": float((d < -EQUAL_TOL).mean() * 100),
        }
    return stats


def print_stats(stats, indent="    "):
    print(f"{indent}{'region':6s} {'pixels':>8s} {'MAE bic':>8s} {'MAE SR':>8s} "
          f"{'gain':>7s} {'better%':>8s} {'worse%':>7s}")
    for name, s in stats.items():
        print(f"{indent}{name:6s} {s['n']:8d} {s['mae_bic']:8.2f} {s['mae_sr']:8.2f} "
              f"{s['mae_bic'] - s['mae_sr']:+7.2f} {s['better']:8.1f} {s['worse']:7.1f}")


def plot_error_maps(bic, sr, hr, err_bic, err_sr, name, psnr_bic, psnr_sr, err_vmax, diff_vmax):
    """윗줄: Bicubic | SRCNN | HR,  아랫줄: |Bic−HR| | |SR−HR| | |Bic−HR| − |SR−HR|."""
    import matplotlib.pyplot as plt

    diff = err_bic - err_sr
    h, w = hr.shape
    fig, axes = plt.subplots(2, 3, figsize=(16, 2 * 5 * h / w + 1.0), layout="constrained")

    top = [
        (bic, f"Bicubic ({psnr_bic:.2f} dB)"),
        (sr, f"SRCNN ({psnr_sr:.2f} dB)"),
        (hr, "HR (GT)"),
    ]
    for ax, (img, label) in zip(axes[0], top):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=10)

    im = axes[1, 0].imshow(err_bic, cmap="inferno", vmin=0, vmax=err_vmax)
    axes[1, 0].set_title(f"|Bicubic − HR|  (MAE {err_bic.mean():.2f})", fontsize=10)
    axes[1, 1].imshow(err_sr, cmap="inferno", vmin=0, vmax=err_vmax)
    axes[1, 1].set_title(f"|SR − HR|  (MAE {err_sr.mean():.2f})", fontsize=10)
    fig.colorbar(im, ax=axes[1, :2].tolist(), shrink=0.8, label="abs error (0-255)")

    better = (diff > EQUAL_TOL).mean() * 100
    worse = (diff < -EQUAL_TOL).mean() * 100
    im_d = axes[1, 2].imshow(diff, cmap="RdBu", vmin=-diff_vmax, vmax=diff_vmax)
    axes[1, 2].set_title(f"|Bic−HR| − |SR−HR|  (blue=better {better:.1f}%, red=worse {worse:.1f}%)",
                         fontsize=9)
    fig.colorbar(im_d, ax=axes[1, 2], shrink=0.8, label="gain (0-255)")

    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(name)
    return fig


def plot_error_vs_gradient(grad, err_bic, err_sr, stats, name, bins):
    """왼쪽: HR gradient 구간별 평균 오차, 오른쪽: 영역별 개선/악화 픽셀 비율."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")

    # gradient를 percentile 기준으로 같은 픽셀 수의 구간으로 나눔
    edges = np.unique(np.percentile(grad, np.linspace(0, 100, bins + 1)))
    idx = np.clip(np.digitize(grad.ravel(), edges[1:-1]), 0, len(edges) - 2)
    centers, m_bic, m_sr = [], [], []
    for b in range(len(edges) - 1):
        sel = idx == b
        if not sel.any():
            continue
        centers.append(grad.ravel()[sel].mean())
        m_bic.append(err_bic.ravel()[sel].mean())
        m_sr.append(err_sr.ravel()[sel].mean())

    ax1.plot(centers, m_bic, "o-", label="Bicubic", color="tab:gray")
    ax1.plot(centers, m_sr, "o-", label="SRCNN", color="tab:blue")
    ax1.set_xscale("symlog", linthresh=1.0)
    ax1.set_xlabel("HR gradient magnitude (Sobel)")
    ax1.set_ylabel("mean abs error (0-255)")
    ax1.set_title("error vs local gradient (equal-count bins)")
    ax1.grid(alpha=0.3)
    ax1.legend()

    x = np.arange(len(REGIONS))
    better = [stats[r]["better"] for r in REGIONS]
    worse = [stats[r]["worse"] for r in REGIONS]
    ax2.bar(x - 0.2, better, 0.4, label="SRCNN better", color="tab:blue")
    ax2.bar(x + 0.2, worse, 0.4, label="SRCNN worse", color="tab:red")
    for i, r in enumerate(REGIONS):
        gain = stats[r]["mae_bic"] - stats[r]["mae_sr"]
        ax2.text(i, max(better[i], worse[i]) + 1, f"gain {gain:+.2f}", ha="center", fontsize=9)
    ax2.set_xticks(x, REGIONS)
    ax2.set_ylabel("% of pixels in region")
    ax2.set_title(f"per-region better/worse (|gain| > {EQUAL_TOL})")
    ax2.set_ylim(0, 105)
    ax2.legend()

    fig.suptitle(name)
    return fig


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
                else Path(__file__).resolve().parent / "figures" / checkpoint.stem / "error_maps")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SRCNN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    low_pct, high_pct = args.edge_pct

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
        # 데이터셋 전체 요약용 (영역별 픽셀을 모두 모아서 계산)
        all_bic = {r: [] for r in ("all", *REGIONS)}
        all_sr = {r: [] for r in ("all", *REGIONS)}

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)

            # test.py와 동일한 입력 생성
            hr = mod_crop(rgb_to_y(image))
            bicubic = degrade(hr)
            x = torch.from_numpy(bicubic.astype(np.float32) / 255.0)[None, None].to(device)
            with torch.no_grad():
                sr = model(x)[0, 0].cpu().numpy()

            # 모두 0~255 float, SRCNN 출력 크기에 맞춰 경계 6px 제거
            hr_f = hr.astype(np.float32)
            hr_c = hr_f[BORDER:-BORDER, BORDER:-BORDER]
            bic_c = bicubic[BORDER:-BORDER, BORDER:-BORDER].astype(np.float32)
            sr_c = np.clip(sr, 0, 1) * 255.0

            err_bic = np.abs(bic_c - hr_c)
            err_sr = np.abs(sr_c - hr_c)
            psnr_bic = peak_signal_noise_ratio(hr_c, bic_c, data_range=255)
            psnr_sr = peak_signal_noise_ratio(hr_c, sr_c, data_range=255)

            # gradient는 crop 전 HR 전체에서 구한 뒤 잘라냄 (경계 효과 방지)
            grad = gradient_magnitude(hr_f)[BORDER:-BORDER, BORDER:-BORDER]
            masks = region_masks(grad, low_pct, high_pct)
            stats = region_stats(err_bic, err_sr, masks)

            print(f"  {image_path.name}: SRCNN={psnr_sr:.2f} dB  Bicubic={psnr_bic:.2f} dB")
            print_stats(stats)

            all_bic["all"].append(err_bic.ravel())
            all_sr["all"].append(err_sr.ravel())
            for r in REGIONS:
                all_bic[r].append(err_bic[masks[r]])
                all_sr[r].append(err_sr[masks[r]])

            err_vmax = args.err_vmax or max(float(np.percentile(err_bic, 99)), 1.0)
            diff_vmax = args.diff_vmax or max(float(np.percentile(np.abs(err_bic - err_sr), 99)), 1.0)

            out_dir = out_root / dataset / image_path.stem
            out_dir.mkdir(parents=True, exist_ok=True)
            name = f"{dataset}/{image_path.stem}"

            fig1 = plot_error_maps(bic_c, sr_c, hr_c, err_bic, err_sr, name,
                                   psnr_bic, psnr_sr, err_vmax, diff_vmax)
            fig1.savefig(out_dir / "error_maps.png", dpi=args.dpi, bbox_inches="tight")

            fig2 = plot_error_vs_gradient(grad, err_bic, err_sr, stats, name, args.bins)
            fig2.savefig(out_dir / "error_vs_gradient.png", dpi=args.dpi, bbox_inches="tight")

            if not args.show:
                plt.close("all")  # 이미지가 많으므로 메모리 해제

        # 데이터셋 전체 요약 (영역 구분은 이미지별 percentile 기준)
        print(f"\n  [{dataset} total]")
        total = {}
        for r in ("all", *REGIONS):
            eb, es = np.concatenate(all_bic[r]), np.concatenate(all_sr[r])
            d = eb - es
            total[r] = {
                "n": int(eb.size),
                "mae_bic": float(eb.mean()),
                "mae_sr": float(es.mean()),
                "better": float((d > EQUAL_TOL).mean() * 100),
                "worse": float((d < -EQUAL_TOL).mean() * 100),
            }
        print_stats(total)

    print(f"\nSaved figures to {out_root}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
