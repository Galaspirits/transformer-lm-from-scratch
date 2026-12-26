# Day 1：Tokenizer 小白教程

## 0. 一句话

**模型只认识数字，不认识文字。Tokenizer 就是“文字 ↔ 数字”的翻译器。**

---

## 1. 为什么需要 tokenizer？

语言模型做的事情，本质是：

```text
看前面的 token → 预测下一个 token
```

但模型内部做的是矩阵乘法，输入必须是数字。所以要先有一个翻译器：

```text
"hello"  →  [46, 43, 50, 50, 53]
```

训练时，我们把文本变成数字；生成时，模型输出数字，再把这些数字翻译回文字。

这一整套“文字 ↔ 数字”的映射，就是 tokenizer。

---

## 2. 什么是 char-level（字符级）tokenizer？

char-level 的意思是：**每个字符就是一个 token**。

- 一个字母 = 一个 token
- 一个标点 = 一个 token
- 一个空格 = 一个 token
- 一个换行 = 一个 token

TinyShakespeare 语料里一共出现了 **65 个不同的字符**，所以词表大小是 65。

实际映射的前几个是：

```text
'\n' → 0    换行
' '  → 1    空格
'!'  → 2
'$'  → 3
'&'  → 4
"'"  → 5
...
```

所以：

```text
"hello" → [46, 43, 50, 50, 53]
```

反过来：

```text
[46, 43, 50, 50, 53] → "hello"
```

这就是 tokenizer 的两个方向：**encode（编码）** 和 **decode（解码）**。

---

## 3. 逐行理解 `tokenizer.py`

### 3.1 `fit`：建立“字符 → 编号”的字典

```python
chars = sorted(set(text))
self.stoi = {ch: i for i, ch in enumerate(chars)}
self.itos = {i: ch for ch, i in self.stoi.items()}
self.vocab_size = len(chars)
```

做了什么：

1. `set(text)`：找出文本里所有不同的字符；
2. `sorted(...)`：排序，保证每次建立映射的顺序一致；
3. `stoi`：string to integer，字符 → 数字；
4. `itos`：integer to string，数字 → 字符；
5. `vocab_size`：不同字符的数量。

**为什么需要两个字典？**

- `encode` 时需要“字符 → 数字”，用 `stoi`；
- `decode` 时需要“数字 → 字符”，用 `itos`；
- 它们互为反向映射。

### 3.2 `encode`：文本 → 数字列表

```python
def encode(self, text):
    return [self.stoi[ch] for ch in text]
```

逐字符查表。例如：

```text
"First Citizen" → [18, 47, 56, 57, 58, 1, 15, 47, 58, 47, 64, 43, 52]
```

注意：char-level 下，`encode` 的输出长度等于字符数。

### 3.3 `decode`：数字列表 → 文本

```python
def decode(self, ids):
    return "".join(self.itos[int(i)] for i in ids)
```

逐数字查表，再拼起来。

### 3.4 round-trip 测试

```python
sample = train_text[:100]
ids = tok.encode(sample)
decoded = tok.decode(ids)
print(decoded == sample)   # True
```

意思是：**编码后再解码，必须和原文完全一样**。这是 tokenizer 最基本的正确性测试。

### 3.5 `save` / `load`

```python
def save(self, path):
    path.write_text(
        json.dumps({"stoi": self.stoi}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
```

只保存 `stoi`。为什么？

- `stoi` 是“字符 → 编号”，是核心映射；
- `itos` 可以由 `stoi` 反转得到，不必重复存；
- JSON 是文本格式，方便查看、跨语言、也方便提交到 Git。

加载时：

```python
tok.stoi = {k: int(v) for k, v in data["stoi"].items()}
tok.itos = {v: k for k, v in tok.stoi.items()}
```

**为什么必须保存？**

因为如果每次重新 `fit`，语料变了，编号可能变：

```text
原来："a" → 0
现在："a" → 3
```

模型 embedding 的第 0 行原来对应 `"a"`，现在对应别的字符，模型就乱了。

---

## 4. 为什么要分 train / val？

代码里：

```python
split = int(len(text) * 0.9)
train_text = text[:split]
val_text = text[split:]
```

- **train**：模型用它来学习；
- **val**：模型没见过，用它来检查“是不是只会背训练集”。

如果直接在训练集上评估：

- 模型可能只是记住了训练文本；
- loss 看起来很低，但换新文本就崩；
- 这叫**过拟合**，你看不出来。

所以验证集的作用是：**检查泛化能力**。

TinyShakespeare 上：

```text
train chars: 1,003,854
val chars:   111,540
val chars not in train vocab: []   # 0 个
```

说明验证集里的字符都在训练词表里，可以正常编码。

---

## 5. 词表大小 65 意味着什么？

意味着 TinyShakespeare 里一共只有 **65 种不同字符**。

如果语料换成中文、emoji、生僻字：

- 中文常用字就有几千个；
- emoji 也有很多；
- 词表会大很多；
- 如果验证集出现训练集没见过的字符，char-level 会直接查不到（`KeyError`），需要加 `<unk>` 或者用 BPE。

char-level 的优缺点：

**优点：**

- 实现简单，容易理解；
- 词表小；
- 没有“分词边界”问题。

**缺点：**

- 序列很长：一句话有多少字符就有多少 token；
- 每个 token 语义太少，模型要自己从字符学出单词；
- 字符级没有“子词”复用；
- 生僻字/新字符需要额外处理。

---

## 6. char-level vs BPE

| | char-level | BPE |
|---|---|---|
| 单位 | 每个字符 | 常见子词/字节对合并后的 token |
| 词表 | 小 | 较大 |
| 序列长度 | 长 | 短 |
| 实现 | 简单 | 需要训练 tokenizer |
| 典型用途 | 教学、小项目、字符级语言模型 | GPT 等大模型 |
| 例子 | `"hello"` → 5 个 token | `"hello"` 可能 → 1 个 token |

**为什么这个项目先用 char-level？**

- 我们是来学 Transformer 的，不是来学分词算法的；
- char-level 代码简单，Day 1 就能跑通；
- 先理解“文本 → 数字 → 模型 → 预测”，后面再换 BPE 很容易。

**什么时候换 BPE？**

- 数据量和模型变大；
- 序列太长，显存/速度成为瓶颈；
- 想用预训练模型（GPT 系列通常用 BPE/tiktoken）；
- 想更接近真实 LLM 的训练流程。

---

## 7. 5 道自测题的“理解要点”

先自己写，再对照下面。

### Q1. `fit` 做了什么？`stoi` / `itos` 是什么？

- `fit` 收集所有不同字符，排序，建立映射；
- `stoi`：字符 → 整数，编码用；
- `itos`：整数 → 字符，解码用；
- 两个字典互为反向映射。

### Q2. `encode` 和 `decode` 的输入输出？

- `encode(text) -> list[int]`；
- `decode(ids) -> str`；
- `decode(encode(text)) == text` 说明映射是双射、没有丢信息。

### Q3. 为什么要分 train / val？

- train 学，val 检查泛化；
- 只在 train 上评估会掩盖过拟合。

### Q4. 词表 65 意味着什么？char-level 的局限？

- 65 个不同字符；
- 中文/emoji 会增大词表；
- 新字符会 OOV；
- 序列长、token 语义弱。

### Q5. char-level vs BPE 的优缺点？

- char-level：简单、词表小；但序列长、语义弱；
- BPE：序列短、子词复用；但需要训练 tokenizer、词表更大；
- 小项目先用 char-level，规模上来或接预训练模型时换 BPE。

---

## 8. 推荐教程/视频

> 说明：`notes/day1_tokenizer.md` 里说的“教程”不是某本指定教材，主要是指本项目的 `README.md` 和 `tokenizer.py`。下面这些是外部补充，按需看，不必全都看。

1. **Andrej Karpathy — Let's build GPT: from scratch, in code, spelled out**  
   https://www.youtube.com/watch?v=kCc8FmEb1nY  
   从字符级 tokenizer 开始，一路写 attention 和小 GPT；和本项目最接近。

2. **Andrej Karpathy — The Unreasonable Effectiveness of Recurrent Neural Networks**  
   http://karpathy.github.io/2015/05/21/rnn-effectiveness/  
   很老的博客，但用 char-level 语言模型讲“预测下一个字符”，适合建立直觉。

3. **Hugging Face NLP Course — Tokenizers**  
   https://huggingface.co/learn/nlp-course/chapter6/1  
   讲 BPE、WordPiece、Unigram 等子词 tokenizer；后面换 BPE 再看。

4. **Jay Alammar — The Illustrated GPT-2**  
   https://jalammar.github.io/illustrated-gpt2/  
   图解 tokenizer、embedding、attention，适合视觉型学习者。

5. **Karpathy — minbpe**  
   https://github.com/karpathy/minbpe  
   从零实现 BPE，等你做完 char-level 之后再看。

---

## 9. 你现在该做什么？

1. 读一遍这个教程；
2. 回到 `notes/day1_tokenizer.md`，**合上教程**，用自己的话回答 5 题；
3. 写完发给我，我帮你检查理解；
4. 然后我们进入 attention 和 Day 2。
