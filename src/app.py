"""Streamlit Web UI: 爱云动 AI 赛事照片评级
特性：
- 完全本机运行（localhost:8501）
- 实时显示每个评估步骤的进度（当前文件、累计成功/失败）
- 单张失败时明确标注失败在哪一步（OpenCV / Gemini API / JSON 解析）
- 等级筛选、维度排序、缩略图网格展示

启动：streamlit run src/app.py
"""
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# 让 streamlit 能找到同目录下的模块
sys.path.insert(0, str(Path(__file__).parent))

import google.generativeai as genai
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import content_score
import tech_score
from combine import (
    GRADE_THRESHOLDS, VETO_RULES, WEIGHT_CONTENT, WEIGHT_TECH, assign_grade,
)

# ============ 页面配置 ============
st.set_page_config(
    page_title="爱云动赛事照片智能评级",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)

PHOTOS_DIR = Path("input_photos")
OUTPUT_DIR = Path("output")
RATINGS_CSV = OUTPUT_DIR / "ratings.csv"

GRADE_COLORS = {
    "A 精品": "#2E7D32", "B 良好": "#1976D2",
    "C 合格": "#F57C00", "D 淘汰": "#C62828",
}


def list_photos():
    return sorted(
        list(PHOTOS_DIR.glob("*.jpg")) + list(PHOTOS_DIR.glob("*.png"))
    )


@st.cache_data
def load_ratings(_mtime: float | None = None):
    """加载 ratings.csv。_mtime 仅用作缓存键，
    csv 一旦在外部被更新（mtime 变化），Streamlit 会自动重新读取。"""
    if RATINGS_CSV.exists():
        return pd.read_csv(RATINGS_CSV).fillna("")
    return None


def get_ratings():
    mtime = RATINGS_CSV.stat().st_mtime if RATINGS_CSV.exists() else None
    return load_ratings(_mtime=mtime)


# ============ 完整评级流程（带进度反馈） ============
def run_full_pipeline():
    files = list_photos()
    n = len(files)
    if n == 0:
        st.error("❌ input_photos/ 是空的，请先放照片")
        return None, None

    failures = {"tech": [], "content": [], "merge": []}
    tech_results, content_results = [], []

    # ----- Step 1: 技术评分 -----
    st.markdown("### Step 1/3 · 技术评分（OpenCV）")
    p1 = st.progress(0.0, text="准备中…")
    info1 = st.empty()
    for i, path in enumerate(files, 1):
        p1.progress(i / n, text=f"[{i}/{n}] 正在评分 {path.name}")
        try:
            r = tech_score.score_image(path)
            if r is None:
                failures["tech"].append((path.name, "OpenCV 读取失败（图像损坏或格式异常）"))
            else:
                tech_results.append(r)
        except Exception as e:
            failures["tech"].append((path.name, f"未知异常: {type(e).__name__}: {e}"))
    info1.success(f"✅ 完成：成功 {len(tech_results)}/{n}，失败 {len(failures['tech'])}")

    # ----- Step 2: 内容评分（Gemini，带 checkpoint 续跑） -----
    st.markdown("### Step 2/3 · 内容评分（Gemini Vision，含 checkpoint 续跑）")
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("❌ 未配置 GEMINI_API_KEY，请在 .env 填写后重启")
        return None, failures
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

    done_before = content_score.load_done_set()
    todo_n = sum(1 for f in files if f.name not in done_before)
    st.caption(
        f"已评 {len(done_before)} 张，本次需评 {todo_n} 张"
        f"{'（全部已评，将跳过此步）' if todo_n == 0 else ''}"
    )

    p2 = st.progress(0.0, text="准备中…")
    info2 = st.empty()
    skipped = 0
    new_ok = 0

    def ui_progress(i, total, path, status):
        nonlocal skipped, new_ok
        if status == "skip_done":
            skipped += 1
            label = f"⏭ [{i}/{total}] 跳过已评 {path.name}"
        elif status == "ok":
            new_ok += 1
            label = f"✓ [{i}/{total}] {path.name} 评分完成"
        else:
            label = f"✗ [{i}/{total}] {path.name} 失败"
        p2.progress(i / total, text=label)

    _, content_failures = content_score.score_all(files, model, on_progress=ui_progress)
    failures["content"].extend(content_failures)

    # 重新读 csv 取所有内容分（含已存的 checkpoint）
    if content_score.OUTPUT.exists():
        content_results = pd.read_csv(content_score.OUTPUT).to_dict("records")

    info2.success(
        f"✅ 完成：跳过 {skipped} 张（已评），新评 {new_ok} 张，失败 {len(content_failures)} 张"
    )

    # ----- Step 3: 合并 + 评级 -----
    st.markdown("### Step 3/3 · 综合评级 + 一票否决")
    if not tech_results or not content_results:
        st.error("❌ 上游有失败，无法合并")
        return None, failures

    tech_df = pd.DataFrame(tech_results)
    content_df = pd.DataFrame(content_results)
    df = tech_df.merge(content_df, on="file_name", how="inner")
    if len(df) < min(len(tech_df), len(content_df)):
        lost = set(tech_df["file_name"]) ^ set(content_df["file_name"])
        for n_ in lost:
            failures["merge"].append((n_, "技术 / 内容评分仅一方有结果，无法合并"))

    df["final_score"] = (
        (df["tech_total"] * WEIGHT_TECH + df["content_total"] * WEIGHT_CONTENT) * 2
    ).round(2)
    grades = df.apply(assign_grade, axis=1)
    df["grade"] = [g for g, _ in grades]
    df["veto_reason"] = [r for _, r in grades]
    df["_sort"] = df.apply(
        lambda r: (1 if r["veto_reason"] else 0, -r["final_score"]), axis=1
    )
    df = df.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    df.to_csv(RATINGS_CSV, index=False, encoding="utf-8-sig")
    st.success(f"🎉 完成 → 已写入 {RATINGS_CSV}")
    return df, failures


# ============ Sidebar ============
with st.sidebar:
    st.title("⚙️ 控制台")

    n_photos = len(list_photos())
    st.metric("待评图片数", f"{n_photos} 张", help="input_photos/ 下的所有 jpg/png")

    st.divider()
    if st.button("🔄 重新评级", type="primary",
                 help="重跑完整评级流程，预计 10 分钟"):
        st.session_state["run_pipeline"] = True

    st.divider()
    st.subheader("📐 评分配置")
    st.write(f"权重：技术 **{WEIGHT_TECH * 100:.0f}%** + 内容 **{WEIGHT_CONTENT * 100:.0f}%**")
    st.write("**等级阈值**")
    for label, t in GRADE_THRESHOLDS:
        if t > 0:
            st.write(f"- {label} ≥ {t}")
        else:
            st.write(f"- {label} 其余 / veto")

    with st.expander("一票否决规则"):
        for col, (t, msg) in VETO_RULES.items():
            st.write(f"- `{col} < {t}` → {msg}")

# ============ 主区域 ============
st.title("🏃 爱云动 AI 赛事照片智能评级")
st.caption("管培生笔试 A2 ｜ 影像生态方向 ｜ 模型：Gemini 2.5 Flash + OpenCV")

# 触发重跑
if st.session_state.get("run_pipeline"):
    df, failures = run_full_pipeline()
    st.session_state["run_pipeline"] = False
    if failures and any(failures.values()):
        with st.expander("⚠️ 失败明细", expanded=True):
            for stage, lst in failures.items():
                if not lst:
                    continue
                st.markdown(f"**{stage} 阶段失败 {len(lst)} 张：**")
                for fname, reason in lst:
                    st.markdown(f"- `{fname}` — {reason}")
    load_ratings.clear()
else:
    df = get_ratings()

if df is None or len(df) == 0:
    st.warning("📸 暂无评级结果。点击侧边栏「重新评级」开始评估。")
    st.stop()

# ============ Tabs ============
tab_results, tab_blind, tab_compare = st.tabs([
    "📊 AI 评级结果", "👀 盲评模式", "🔍 准确性对比"
])

HUMAN_CSV = OUTPUT_DIR / "human_ratings.csv"


# ---------- Tab 1: AI 评级结果 ----------
with tab_results:
    veto_n = (df["veto_reason"].astype(str).str.len() > 0).sum() if "veto_reason" in df else 0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("总数", len(df))
    c2.metric("平均分", f"{df['final_score'].mean():.1f}")
    c3.metric("最高分", f"{df['final_score'].max():.1f}")
    c4.metric("中位数", f"{df['final_score'].median():.1f}")
    c5.metric("Veto 数", veto_n, help="一票否决触发数量")

    grade_counts = df["grade"].value_counts().sort_index()
    st.bar_chart(
        pd.DataFrame({"数量": grade_counts.values}, index=grade_counts.index),
        height=200, color="#1976D2",
    )

    st.divider()
    left, right = st.columns([1, 4])

    with left:
        st.markdown("### 🎯 筛选")
        selected = st.multiselect(
            "等级",
            options=sorted(df["grade"].unique()),
            default=sorted(df["grade"].unique()),
        )
        sort_options = {
            "总分": "final_score", "技术分": "tech_total", "内容分": "content_total",
            "瞬间": "moment", "情感": "emotion", "故事": "story", "体育精神": "spirit",
        }
        sort_label = st.selectbox("排序维度", options=list(sort_options.keys()))
        top_n = st.slider("展示数量", 4, len(df), value=min(20, len(df)), step=4)

    filtered = (
        df[df["grade"].isin(selected)]
        .sort_values(sort_options[sort_label], ascending=False)
        .head(top_n)
    )

    with right:
        st.markdown(f"### 📊 结果（共 {len(filtered)} 张）")
        cols_per_row = 4
        for i in range(0, len(filtered), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(row_cols):
                if i + j >= len(filtered):
                    break
                row = filtered.iloc[i + j]
                with col:
                    photo = PHOTOS_DIR / row["file_name"]
                    if photo.exists():
                        st.image(str(photo), use_container_width=True)
                    color = GRADE_COLORS.get(row["grade"], "#666")
                    st.markdown(
                        f"**#{int(row['rank'])} · {row['final_score']:.1f}分** "
                        f"<span style='color:{color};font-weight:600'>● {row['grade']}</span>",
                        unsafe_allow_html=True,
                    )
                    veto = str(row.get("veto_reason", "")).strip()
                    if veto:
                        st.caption(f"🚫 {veto}")
                    st.caption(f"💡 {row.get('comment', '')}")
                    with st.expander("查看分项"):
                        st.write(
                            f"**技术** {row['tech_total']:.1f}/50 ｜ "
                            f"清晰 {row['sharpness']:.1f}/10 ｜ "
                            f"曝光 {row['exposure']:.1f}/15"
                        )
                        st.write(
                            f"构图 {row['composition']:.1f}/15 ｜ "
                            f"色彩 {row['color']:.1f}/10"
                        )
                        st.write(
                            f"**内容** {int(row['content_total'])}/50 ｜ "
                            f"瞬间 {int(row['moment'])} ｜ 情感 {int(row['emotion'])} ｜ "
                            f"故事 {int(row['story'])} ｜ 体育 {int(row['spirit'])}"
                        )

    with st.expander("📋 完整数据表（含所有分项）"):
        show_cols = [
            "rank", "file_name", "grade", "final_score",
            "tech_total", "content_total", "veto_reason", "comment",
        ]
        st.dataframe(
            df[show_cols], hide_index=True,
            use_container_width=True, height=400,
        )
        st.download_button(
            "⬇️ 下载完整 ratings.csv",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="ratings.csv", mime="text/csv",
        )


# ---------- Tab 2: 盲评模式 ----------
with tab_blind:
    st.markdown("### 👀 盲评模式 —— 不看 AI 分数，凭直觉打 0-100 分")
    st.caption(
        "用途：验证 AI 评级与人类直觉判断的一致性。"
        "系统会随机抽一张你还没评的图，你打分提交后会自动跳到下一张。"
    )

    if HUMAN_CSV.exists():
        human_df = pd.read_csv(HUMAN_CSV)
    else:
        human_df = pd.DataFrame(columns=["file_name", "human_score", "timestamp"])
    rated = set(human_df["file_name"].astype(str).tolist())

    all_files = list_photos()
    unrated = [f for f in all_files if f.name not in rated]

    cm1, cm2 = st.columns(2)
    cm1.metric("已盲评", f"{len(rated)} 张")
    cm2.metric("剩余", f"{len(unrated)} 张")

    if not unrated:
        st.success("✅ 全部图片已盲评，请到「准确性对比」Tab 查看分析")
    else:
        if (
            "blind_current" not in st.session_state
            or st.session_state.blind_current is None
            or st.session_state.blind_current.name in rated
        ):
            import random
            st.session_state.blind_current = random.choice(unrated)

        photo = st.session_state.blind_current

        col_pic, col_form = st.columns([2, 1])
        with col_pic:
            st.image(str(photo), use_container_width=True)
            st.caption(f"📷 {photo.name}")
        with col_form:
            st.markdown("#### 你给这张图打几分？")
            st.caption("**关键维度参考**：技术（清晰/曝光/构图）+ 内容（瞬间/情感/故事/体育精神）")
            score = st.slider("0-100 分", 0, 100, 60, 5, key=f"slider_{photo.name}")

            ca, cb = st.columns(2)
            with ca:
                if st.button("✅ 提交", type="primary", use_container_width=True):
                    new_row = pd.DataFrame([{
                        "file_name": photo.name,
                        "human_score": score,
                        "timestamp": pd.Timestamp.now().isoformat(),
                    }])
                    write_header = not HUMAN_CSV.exists() or HUMAN_CSV.stat().st_size == 0
                    new_row.to_csv(
                        HUMAN_CSV, mode="a", header=write_header,
                        index=False, encoding="utf-8-sig",
                    )
                    st.session_state.blind_current = None
                    st.rerun()
            with cb:
                if st.button("⏭ 跳过", use_container_width=True):
                    st.session_state.blind_current = None
                    st.rerun()

    if len(rated) > 0:
        with st.expander("📜 已盲评记录"):
            st.dataframe(human_df, hide_index=True, use_container_width=True)


# ---------- Tab 3: 准确性对比 ----------
with tab_compare:
    st.markdown("### 🔍 AI 评级 vs 人工盲评 一致性分析")

    if not HUMAN_CSV.exists():
        st.info("📝 还没开始盲评。请到「盲评模式」Tab 至少评 3 张。")
    else:
        human_df = pd.read_csv(HUMAN_CSV)
        merged = df.merge(human_df, on="file_name", how="inner")

        if len(merged) < 3:
            st.info(f"📝 已盲评 {len(merged)} 张，再评 {3 - len(merged)} 张可以算相关系数")
        else:
            # Spearman 等级相关（用 rank().corr()，不依赖 scipy）
            rho = merged["final_score"].rank().corr(merged["human_score"].rank())
            mae = (merged["final_score"] - merged["human_score"]).abs().mean()
            agree_pct = ((merged["final_score"] - merged["human_score"]).abs() <= 10).mean() * 100

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("对比样本", f"{len(merged)} 张")
            k2.metric("Spearman ρ", f"{rho:.3f}",
                      help="等级相关系数，>0.7 视为高度一致；越接近 1 越好")
            k3.metric("平均绝对误差", f"{mae:.1f} 分",
                      help="单位：满分 100 制下的平均误差")
            k4.metric("±10 分一致率", f"{agree_pct:.0f}%",
                      help="AI 与人工分差在 ±10 之内的比例")

            # Scatter
            st.markdown("#### 散点图：AI 分（X 轴） vs 人工分（Y 轴）")
            st.caption("理想情况下点应分布在 y=x 对角线附近")
            st.scatter_chart(
                merged.rename(columns={"final_score": "AI 分", "human_score": "人工分"}),
                x="AI 分", y="人工分", height=400,
            )

            # 分歧最大表
            disagree = merged[["file_name", "final_score", "human_score", "grade"]].copy()
            disagree["差异(AI-人)"] = (
                merged["final_score"] - merged["human_score"]
            ).round(1)
            disagree = disagree.reindex(
                disagree["差异(AI-人)"].abs().sort_values(ascending=False).index
            )
            st.markdown("#### 分歧最大的图（建议人工复核 prompt 或阈值）")
            st.dataframe(disagree.head(10), hide_index=True, use_container_width=True)

            st.download_button(
                "⬇️ 下载对比数据 (csv)",
                data=disagree.to_csv(index=False).encode("utf-8-sig"),
                file_name="human_vs_ai.csv", mime="text/csv",
            )

        st.divider()
        if st.button("🗑️ 重置盲评数据", help="清空 human_ratings.csv 重新开始"):
            HUMAN_CSV.unlink(missing_ok=True)
            st.session_state.blind_current = None
            st.rerun()
