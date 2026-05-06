"""一次性数据准备脚本：
1. 把 input_photos/ 下的 .avif 转成 .jpg（用 macOS 自带 sips）
2. 从 LoremFlickr 下载更多 marathon/running 图直到总数 ≥ TARGET
用法：python src/setup_data.py
"""
import subprocess
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

PHOTOS_DIR = Path("input_photos")
TARGET = 100  # 目标张数（人工盲评数据反馈：扩大数据集以提升相关系数显著性）
TAGS = [
    "marathon", "running,race", "running,sport",
    "trail,running", "marathon,runner", "athletics,track",
    "running,athlete", "race,finish",
]

def convert_avif():
    avifs = list(PHOTOS_DIR.glob("*.avif"))
    if not avifs:
        print("→ 没有 .avif 需要转换")
        return
    print(f"→ 转换 {len(avifs)} 张 .avif → .jpg")
    for f in avifs:
        out = f.with_suffix(".jpg")
        if out.exists():
            f.unlink()
            continue
        r = subprocess.run(
            ["sips", "-s", "format", "jpeg", str(f), "--out", str(out)],
            capture_output=True
        )
        if r.returncode == 0:
            f.unlink()
            print(f"  ✅ {f.name} → {out.name}")
        else:
            print(f"  ❌ {f.name} 转换失败")

def count_photos():
    return len(list(PHOTOS_DIR.glob("*.jpg")) + list(PHOTOS_DIR.glob("*.png")))

def download_more(needed):
    """只把"实际新下载"的图片计入 ok，已存在的跳过。
    通过递增 idx 找下一个未占用编号，避免覆盖现有文件。
    """
    print(f"→ 从 LoremFlickr 下载 {needed} 张新图")
    ok = 0
    idx = 0
    while ok < needed and idx < 999:
        idx += 1
        out = PHOTOS_DIR / f"flickr_{idx:03d}.jpg"
        if out.exists():
            continue  # 跳过已有，不计入 ok
        tag = TAGS[idx % len(TAGS)]
        url = f"https://loremflickr.com/1024/768/{tag}?lock={idx}"
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=15) as r:
                data = r.read()
            if len(data) < 5000:
                continue
            out.write_bytes(data)
            ok += 1
            if ok % 5 == 0:
                print(f"  已下载 {ok}/{needed}")
        except (URLError, TimeoutError) as e:
            print(f"  ⚠️  跳过：{e}")

if __name__ == "__main__":
    PHOTOS_DIR.mkdir(exist_ok=True)
    convert_avif()
    current = count_photos()
    print(f"→ 当前已有 {current} 张")
    if current < TARGET:
        download_more(TARGET - current)
    final = count_photos()
    print(f"\n🎉 完成：input_photos/ 共 {final} 张照片")
