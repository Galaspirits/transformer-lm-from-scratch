"""下载 Day 1 用的小语料：TinyShakespeare（约 1MB，char-rnn 常用）。

运行：
    .venv\\Scripts\\python.exe data\\download_tinyshakespeare.py
"""

from pathlib import Path
from urllib.request import urlretrieve

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = Path(__file__).resolve().parent / "tinyshakespeare.txt"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 0:
        print(f"已存在: {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")
    else:
        print("下载中:", URL)
        urlretrieve(URL, OUT)
        print(f"已保存: {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")

    text = OUT.read_text(encoding="utf-8")
    print("字符数:", len(text))
    print("前 100 个字符:")
    print(repr(text[:100]))


if __name__ == "__main__":
    main()
