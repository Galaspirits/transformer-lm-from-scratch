"""Day 1: 字符级 tokenizer（char-level）。

这是最小的 tokenizer：每个字符映射成一个整数 id。
先跑通它，再在后面的 Day 中用 BPE/更大语料替换。

运行：
    .venv\\Scripts\\python.exe tokenizer.py
"""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


class CharTokenizer:
    def __init__(self, text: str | None = None):
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.vocab_size = 0
        if text is not None:
            self.fit(text)

    def fit(self, text: str) -> "CharTokenizer":
        chars = sorted(set(text))  #找出文本里所有不同的字符
        self.stoi = {ch: i for i, ch in enumerate(chars)}  #字符-数字
        self.itos = {i: ch for ch, i in self.stoi.items()} #数字-字符
        self.vocab_size = len(chars) # 不同字符的数量 
        return self

    def encode(self, text: str) -> list[int]:  # 文本-数字列表
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:  #数字列表-文本
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(   #调用方法，直接把字符串写入文件，会自动打卡、写入、关闭文件
            json.dumps({"stoi": self.stoi}, ensure_ascii=False, indent=2),   #把python对象转为JSON字符串
            encoding="utf-8",  #指定文件写入编码为utf-8,防止中文乱码
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        tok.stoi = {k: int(v) for k, v in data["stoi"].items()}
        tok.itos = {v: k for k, v in tok.stoi.items()}
        tok.vocab_size = len(tok.stoi)
        return tok


def main() -> None:
    data_file = DATA / "tinyshakespeare.txt"
    if not data_file.exists():
        data_file = DATA / "sample.txt"
    text = data_file.read_text(encoding="utf-8")

    # 简单 90/10 划分：前 90% 训练，后 10% 验证
    n = len(text)
    split = int(n * 0.9)
    train_text, val_text = text[:split], text[split:]  #train：模型用它来学习；val：模型没见过，用它来检查“是不是只会背训练集”

    tok = CharTokenizer(train_text)
    print("data file:", data_file.name)
    print("vocab size:", tok.vocab_size)
    print("train chars:", len(train_text), "val chars:", len(val_text))
    print("first 100 chars:", repr(train_text[:100]))
#编码后再解码，必须和原文完全一样。这个是tokenizer最基本的正确性测试。
    sample = train_text[:100]    # 将原本长文本字符串切片取前100个字符用来做往返测试round-trip test
    ids = tok.encode(sample)  #得到编码后的token序列，是模型输入的形式
    decoded = tok.decode(ids) # 解码出来的文本
    print("encoded first 20 ids:", ids[:20])
    print("round-trip OK:", decoded == sample) # 比较还原后的文本和最开始的原文是否一模一样

    unknown = sorted(set(val_text) - set(train_text))
    print("val chars not in train vocab:", unknown[:20], "count:", len(unknown))

    out = ROOT / "tokenizer.json"
    tok.save(out)
    print("saved:", out)

    tok2 = CharTokenizer.load(out)
    print("reload round-trip OK:", tok2.decode(tok2.encode(sample)) == sample)


if __name__ == "__main__":
    main()
