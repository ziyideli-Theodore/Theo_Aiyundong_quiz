"""综合评级：合并 tech_scores.csv 和 content_scores.csv，
按权重计算总分（0-100），分 ABCD 四档，输出最终 ratings.csv。

权重设计：技术 50% + 内容 50%（与原题鉴评标准一致）。
等级阈值（绝对分数）：
    A 精品  ≥ 75  — 兼具技术与内容双高
    B 良好  60-74 — 整体合格，至少一维度突出
    C 合格  45-59 — 可用，但区分度低
    D 淘汰  < 45  — 技术或内容明显不足

用法：python src/combine.py
"""
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path("output")
TECH_CSV = OUTPUT_DIR / "tech_scores.csv"
CONTENT_CSV = OUTPUT_DIR / "content_scores.csv"
FINAL_CSV = OUTPUT_DIR / "ratings.csv"

WEIGHT_TECH = 0.5
WEIGHT_CONTENT = 0.5

GRADE_THRESHOLDS = [
    ("A 精品", 75),
    ("B 良好", 60),
    ("C 合格", 45),
    ("D 淘汰", 0),
]

# 一票否决阈值：任一项触发即强制判 D，防止某维度严重不足被其他维度拉高总分
VETO_RULES = {
    "sharpness": (2.0, "严重模糊（清晰度近 0）"),
    "exposure": (3.0, "曝光严重失控（极端过曝/欠曝）"),
    "content_total": (15, "内容与赛事无关或表现极差（基于人工盲评数据 v2 调整：10→15）"),
}


def check_veto(row) -> list[str]:
    reasons = []
    for col, (threshold, msg) in VETO_RULES.items():
        if row[col] < threshold:
            reasons.append(msg)
    return reasons


def assign_grade(row) -> tuple[str, str]:
    veto = check_veto(row)
    if veto:
        return "D 淘汰", "；".join(veto)
    for label, threshold in GRADE_THRESHOLDS:
        if row["final_score"] >= threshold:
            return label, ""
    return "D 淘汰", ""


def main():
    if not TECH_CSV.exists() or not CONTENT_CSV.exists():
        raise SystemExit(
            f"❌ 缺少前置 csv：先跑 tech_score.py 和 content_score.py"
        )

    tech = pd.read_csv(TECH_CSV)
    content = pd.read_csv(CONTENT_CSV)
    print(f"→ 技术评分 {len(tech)} 条，内容评分 {len(content)} 条")

    df = tech.merge(content, on="file_name", how="inner")
    print(f"→ 合并后 {len(df)} 条")

    # 加权总分（tech_total 和 content_total 均为 0-50，直接加权后 ×2 拉到 0-100）
    df["final_score"] = (
        df["tech_total"] * WEIGHT_TECH + df["content_total"] * WEIGHT_CONTENT
    ) * 2
    df["final_score"] = df["final_score"].round(2)

    grade_results = df.apply(assign_grade, axis=1)
    df["grade"] = [g for g, _ in grade_results]
    df["veto_reason"] = [r for _, r in grade_results]

    # 按总分降序，但 veto 的强制排到末尾
    df["_sort_key"] = df.apply(
        lambda r: (1 if r["veto_reason"] else 0, -r["final_score"]), axis=1
    )
    df = df.sort_values("_sort_key").drop(columns="_sort_key").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    # 整理输出列顺序
    main_cols = [
        "rank", "file_name", "grade", "final_score", "veto_reason",
        "tech_total", "sharpness", "exposure", "composition", "color",
        "content_total", "moment", "emotion", "story", "spirit",
        "comment",
    ]
    debug_cols = [c for c in df.columns if c.startswith("_")]
    df = df[main_cols + debug_cols]

    df.to_csv(FINAL_CSV, index=False, encoding="utf-8-sig")
    print(f"\n✅ 输出 → {FINAL_CSV}")

    print(f"\n— 等级分布 —")
    grade_counts = df["grade"].value_counts().sort_index()
    for grade, count in grade_counts.items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"  {grade}: {count:3d} 张 ({pct:5.1f}%) {bar}")

    print(f"\n— 总分分布 —")
    print(df["final_score"].describe().round(2).to_string())

    print(f"\n— Top 10 精品 —")
    top10 = df.head(10)[["rank", "file_name", "grade", "final_score", "comment"]]
    print(top10.to_string(index=False))


if __name__ == "__main__":
    main()
