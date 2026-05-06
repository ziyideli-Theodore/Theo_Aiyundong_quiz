"""内容评分（Gemini Vision）：4 大维度 10 子项，各 0-5 分，共 50 分。
对齐爱云动「月度好照片」内容审核 50 分大类。

设计理由：把 15 分拆成 3 个 0-5 子项 → AI 给小范围分数更稳定，
避免所有照片都扎堆 12-13 分，提升区分度。

用法：
    python src/content_score.py                    # 全量批处理
    python src/content_score.py path/to/image.jpg  # 单图调试
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import google.generativeai as genai
import pandas as pd
from PIL import Image
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

PHOTOS_DIR = Path("input_photos")
OUTPUT = Path("output/content_scores.csv")
PROMPT_FILE = Path("prompts/content_prompt.txt")

PROMPT = """你是【爱云动】平台的体育摄影评审专家。
本平台业务以【马拉松、越野赛、自行车赛】等大规模竞技赛事为主，
**核心价值在于多人竞技、对抗、并肩冲刺、超越等"竞争性瞬间"**。
请用这一业务定位严格评价照片的【内容价值】。

按以下 4 大维度 10 子项打分，每个子项 0-5 整数。
评分严格区分度：5=极佳/罕见  4=优秀  3=合格  2=平淡  1=较差  0=完全没有
**不要给所有子项都打 4-5 分**；普通照片该打 2-3 就打 2-3。

★ 重要业务规则（违反即在相关子项判 0-1 分）：
1. 【竞技性】单人独自跑步/训练/广告写真/赛后合影/生活记录类，
   atmosphere 与 determination 应打 0-2 分（缺乏多人竞技感）
2. 【赛事性】无清晰赛事元素（号码布、赛道、人群、终点拱门、计时器）的图，
   context 应打 0-1 分（不是真正的赛事场景）
3. 【动作性】静止站立/合影/休憩等非动态瞬间，
   action_peak 与 decisive_moment 应打 0-2 分
4. 【加分项】**多人并跑、领先集团、超越对手、终点冲刺、赛道密集人群**等
   "多人竞争"画面，atmosphere、visual_impact、decisive_moment 可打 4-5 分

【1. 瞬间典型性（满分 15）】
- action_peak: 是否捕捉到动作峰值（腾空、冲刺、撞线、跨越、超越对手）
- expression: 表情/神态是否生动有张力（坚毅、痛苦、释放）
- decisive_moment: 是否具有"决定性瞬间"特质——多人对抗中的关键节点

【2. 情感感染力（满分 15）】
- emotion: 情感传达是否打动人
- authenticity: 是否真实自然，无摆拍痕迹
- visual_impact: 视觉冲击力（构图气势、动感、多人画面张力）

【3. 故事叙事性（满分 10）】
- subject_clarity: 主体是否清晰突出
- context: 赛事场景识别（号码布、赛道、人群、终点等明确赛事元素）。
  **仅风景/室内/无赛事元素打 0-1**

【4. 体育精神（满分 10）】
- determination: 拼搏专注的体现，含"竞争压力下的坚持"
- atmosphere: **竞技氛围 — 多人比拼、对抗、并肩冲刺、领先集团**。
  **单人独跑/独自训练/合影 / 生活记录类打 0-2**

返回严格 JSON（不要包裹 markdown 代码块，键名英文）：
{
  "action_peak": int 0-5,
  "expression": int 0-5,
  "decisive_moment": int 0-5,
  "emotion": int 0-5,
  "authenticity": int 0-5,
  "visual_impact": int 0-5,
  "subject_clarity": int 0-5,
  "context": int 0-5,
  "determination": int 0-5,
  "atmosphere": int 0-5,
  "comment": "30 字以内中文点评，说明这张照片的最大亮点或最大问题"
}
"""

PROMPT_FILE.parent.mkdir(exist_ok=True)
PROMPT_FILE.write_text(PROMPT, encoding="utf-8")

SUB_KEYS = [
    "action_peak", "expression", "decisive_moment",
    "emotion", "authenticity", "visual_impact",
    "subject_clarity", "context",
    "determination", "atmosphere",
]


def parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def score_image(path: Path, model, max_retries: int = 3) -> dict | None:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")

    for attempt in range(max_retries):
        try:
            resp = model.generate_content(
                [PROMPT, img],
                generation_config={
                    "temperature": 0.2,
                    "response_mime_type": "application/json",
                },
            )
            data = parse_json(resp.text)

            moment = data["action_peak"] + data["expression"] + data["decisive_moment"]
            emotion = data["emotion"] + data["authenticity"] + data["visual_impact"]
            story = data["subject_clarity"] + data["context"]
            spirit = data["determination"] + data["atmosphere"]

            return {
                "file_name": path.name,
                "moment": moment,
                "emotion": emotion,
                "story": story,
                "spirit": spirit,
                "content_total": moment + emotion + story + spirit,
                "comment": data.get("comment", "").strip(),
                **{f"_{k}": data[k] for k in SUB_KEYS},
            }
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"\n  ⚠️  {path.name} 失败（已重试 {max_retries} 次）：{e}")
                return None
            wait = 2 ** attempt * 3
            time.sleep(wait)


def load_done_set() -> set[str]:
    """读取现有 csv，返回已成功评分的 file_name 集合。
    用于 checkpoint 续跑——意外中断/部分失败后重新运行可跳过已完成的。
    """
    if not OUTPUT.exists() or OUTPUT.stat().st_size == 0:
        return set()
    try:
        existing = pd.read_csv(OUTPUT)
        return set(existing["file_name"].astype(str).tolist())
    except Exception:
        return set()


def append_row(row: dict) -> None:
    """单行 append 到 csv，每张图评完立刻落盘（防中断丢数据）。"""
    OUTPUT.parent.mkdir(exist_ok=True)
    write_header = not OUTPUT.exists() or OUTPUT.stat().st_size == 0
    pd.DataFrame([row]).to_csv(
        OUTPUT, mode="a", header=write_header,
        index=False, encoding="utf-8-sig",
    )


def score_all(files: list[Path], model, on_progress=None) -> tuple[int, list[tuple[str, str]]]:
    """对 files 列表批量评分，自动从 checkpoint 续跑。

    on_progress(idx, total, path, status): 可选回调，UI 用来更新进度条。
        status ∈ {"skip_done", "ok", "failed"}

    返回 (本次新评成功数, 失败列表[(file_name, reason)])
    """
    done = load_done_set()
    failures: list[tuple[str, str]] = []
    success = 0

    for i, path in enumerate(files, 1):
        if path.name in done:
            if on_progress:
                on_progress(i, len(files), path, "skip_done")
            continue

        r = score_image(path, model)
        if r is None:
            failures.append((path.name, "Gemini API 重试 3 次后仍失败"))
            if on_progress:
                on_progress(i, len(files), path, "failed")
        else:
            append_row(r)
            success += 1
            if on_progress:
                on_progress(i, len(files), path, "ok")

        time.sleep(0.5)  # 节流，缓冲 Gemini 限速

    return success, failures


if __name__ == "__main__":
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]

    if force and OUTPUT.exists():
        OUTPUT.unlink()
        print("→ 已清除旧 csv（--force）")

    model = genai.GenerativeModel(MODEL_NAME)

    # 单图调试模式
    if args:
        r = score_image(Path(args[0]), model)
        if r:
            for k, v in r.items():
                print(f"  {k}: {v}")
        sys.exit(0)

    files = sorted(
        list(PHOTOS_DIR.glob("*.jpg")) + list(PHOTOS_DIR.glob("*.png"))
    )
    done = load_done_set()
    todo_count = sum(1 for f in files if f.name not in done)

    print(f"→ 共 {len(files)} 张，已评 {len(done)} 张，本次需评 {todo_count} 张")
    print(f"  模型 {MODEL_NAME}，Gemini 免费档 10 RPM，预计 {todo_count * 6 // 60} 分钟")
    if todo_count == 0:
        print("✅ 全部已评，无需重跑（如要重评请加 --force）")
        sys.exit(0)

    pbar = tqdm(total=todo_count)

    def cli_progress(_i, _total, path, status):
        if status != "skip_done":
            pbar.update(1)
            pbar.set_postfix_str(f"{path.name[:25]}…{status}")

    success, failures = score_all(files, model, on_progress=cli_progress)
    pbar.close()

    print(f"\n✅ 本次新评 {success} 张，失败 {len(failures)} 张")
    if failures:
        print("失败明细：")
        for fname, reason in failures:
            print(f"  - {fname}: {reason}")

    df = pd.read_csv(OUTPUT)
    print(f"\n📊 csv 累计 {len(df)} 行")
    print("— 分数分布 —")
    print(df[["moment", "emotion", "story", "spirit", "content_total"]]
          .describe().round(2))
