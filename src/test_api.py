"""Step 1.3: 验证 Gemini API 联通性
用法：python src/test_api.py
预期：终端打印 "API OK" 和一段 Gemini 返回的文本
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-exp")

if not api_key or api_key == "your_api_key_here":
    print("❌ 没找到 GEMINI_API_KEY，请在 .env 里填好")
    sys.exit(1)

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name)

print(f"→ 用模型 {model_name} 测试纯文本调用...")
resp = model.generate_content("用一句话回答：什么是好的体育摄影？")
print(f"✅ 文本调用 OK：{resp.text.strip()[:80]}...")

print(f"\n→ 测试图像理解（需要 input_photos/ 里至少 1 张图）...")
photos = list(Path("input_photos").glob("*.[jJ][pP][gG]")) + \
         list(Path("input_photos").glob("*.[pP][nN][gG]"))
if not photos:
    print("⚠️  input_photos/ 里没图，跳过图像测试。先放几张图再跑一次。")
    sys.exit(0)

from PIL import Image
img = Image.open(photos[0])
resp = model.generate_content(["这张图里大概是什么场景？一句话。", img])
print(f"✅ 图像理解 OK：{resp.text.strip()[:120]}")
print(f"\n🎉 API 全部联通，可以进入下一步")
