"""技术评分（OpenCV）：4 个维度共 50 分
对齐爱云动「月度好照片」技术审核 50 分大类。

用法：
    python src/tech_score.py                    # 全量批处理 → output/tech_scores.csv
    python src/tech_score.py path/to/image.jpg  # 单图调试

输出列：file_name, sharpness(0-10), exposure(0-15), composition(0-15),
       color(0-10), tech_total(0-50), 以及若干调试用的原始值
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

PHOTOS_DIR = Path("input_photos")
OUTPUT = Path("output/tech_scores.csv")


def score_sharpness(gray):
    """清晰度 0-10：拉普拉斯方差（图像二阶导）。
    经验阈值：<50 模糊，500-1500 清晰，>2000 极锐。
    用 log10 缩放避免高分扎堆。
    """
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    score = (np.log10(max(var, 1)) - 1.5) / 1.8 * 10
    return float(np.clip(score, 0, 10)), round(var, 1)


def score_exposure(gray):
    """曝光 0-15：均值偏离 128 + 过曝/欠曝像素占比惩罚。"""
    mean = float(gray.mean())
    deviation = abs(mean - 128) / 128
    over = float((gray > 245).sum() / gray.size)
    under = float((gray < 10).sum() / gray.size)
    base = 15 * (1 - deviation * 0.6)
    penalty = (over + under) * 40
    score = base - penalty
    return float(np.clip(score, 0, 15)), {
        "mean": round(mean, 1),
        "over_pct": round(over * 100, 2),
        "under_pct": round(under * 100, 2),
    }


def score_composition(gray):
    """构图 0-15：用 Canny 边缘的重心到最近三分点的距离评分。
    距离越近三分点 → 主体放在视觉热区 → 高分。
    """
    h, w = gray.shape
    edges = cv2.Canny(gray, 100, 200)
    if edges.sum() == 0:
        return 7.5, {"reason": "no_edges"}
    ys, xs = np.where(edges > 0)
    cx, cy = float(xs.mean()) / w, float(ys.mean()) / h
    thirds = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3)]
    dist = min(np.hypot(cx - tx, cy - ty) for tx, ty in thirds)
    score = 15 * (1 - dist / 0.5)
    return float(np.clip(score, 0, 15)), {
        "cx": round(cx, 2), "cy": round(cy, 2), "min_dist": round(dist, 3)
    }


def score_color(img_bgr):
    """色彩 0-10：HSV 饱和度均值的健康区间评分。
    过低（<30）= 灰暗发闷；过高（>180）= 艳俗失真；适中 80-150 最佳。
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat_mean = float(hsv[:, :, 1].mean())
    if 80 <= sat_mean <= 150:
        score = 10.0
    elif sat_mean < 80:
        score = 10 * (sat_mean / 80)
    else:
        score = 10 * max(0, 1 - (sat_mean - 150) / 105)
    return float(np.clip(score, 0, 10)), {"sat_mean": round(sat_mean, 1)}


def score_image(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    if max(img.shape[:2]) > 1024:
        scale = 1024 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sharp, sharp_raw = score_sharpness(gray)
    expo, expo_meta = score_exposure(gray)
    comp, comp_meta = score_composition(gray)
    color, color_meta = score_color(img)

    return {
        "file_name": path.name,
        "sharpness": round(sharp, 2),
        "exposure": round(expo, 2),
        "composition": round(comp, 2),
        "color": round(color, 2),
        "tech_total": round(sharp + expo + comp + color, 2),
        "_sharp_var": sharp_raw,
        "_exp_mean": expo_meta["mean"],
        "_exp_over_pct": expo_meta["over_pct"],
        "_exp_under_pct": expo_meta["under_pct"],
        "_comp_dist": comp_meta.get("min_dist"),
        "_sat_mean": color_meta["sat_mean"],
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        r = score_image(Path(sys.argv[1]))
        if r is None:
            print("❌ 读取失败")
            sys.exit(1)
        for k, v in r.items():
            print(f"  {k}: {v}")
        sys.exit(0)

    files = sorted(
        list(PHOTOS_DIR.glob("*.jpg")) + list(PHOTOS_DIR.glob("*.png"))
    )
    print(f"→ 技术评分 {len(files)} 张")
    results = [r for f in tqdm(files) if (r := score_image(f)) is not None]

    df = pd.DataFrame(results)
    OUTPUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"\n✅ 输出 → {OUTPUT}")
    print("\n— 分数分布 —")
    print(df[["sharpness", "exposure", "composition", "color", "tech_total"]]
          .describe().round(2))
