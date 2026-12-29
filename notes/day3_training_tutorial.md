# Day 3 带学教程：训练字符级 GPT

> 目标：用 Day 2 的 `GPT` 跑一次真正的训练，确认 loss 下降、checkpoint 可用、生成文本变得像英文。

---

## 0. 运行前确认

在项目目录下，确认数据、tokenizer 和 GPU 都正常：

```powershell
cd "C:\Users\admin\Desktop\我一定能找到一份好工作的\transformer-lm-from-scratch"

$env:OPENBLAS_NUM_THREADS = "1"

Test-Path "data\tinyshakespeare.txt"
Test-Path "tokenizer.json"

.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

应该看到 CUDA 可用。

---

## 1. 新建 `train.py`

把下面的代码保存在项目根目录，和 `model.py`、`tokenizer.py` 同级。

```python
import time
from dataclasses import asdict
from pathlib import Path

import torch

from model import Config, GPT
from tokenizer import CharTokenizer


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "tinyshakespeare.txt"
TOKENIZER_FILE = ROOT / "tokenizer.json"
CKPT_DIR = ROOT / "checkpoints"
CKPT_PATH = CKPT_DIR / "day3_gpt.pt"
SAMPLE_FILE = ROOT / "samples" / "day3_sample.txt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32
EVAL_EVERY = 250
EVAL_ITERS = 50
MAX_STEPS = 2000          # 第一次先改成 50，跑通后再改回 2000
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED = 1337

CFG = Config()
BLOCK_SIZE = CFG.context_length


def load_data():
    text = DATA_FILE.read_text(encoding="utf-8")
    tok = CharTokenizer.load(TOKENIZER_FILE)

    split = int(len(text) * 0.9)
    train_text = text[:split]
    val_text = text[split:]

    train_data = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tok.encode(val_text), dtype=torch.long)
    return tok, train_data, val_data


def get_batch(split, train_data, val_data):
    data = train_data if split == "train" else val_data
    starts = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))

    x = torch.stack([data[i:i + BLOCK_SIZE] for i in starts])
    y = torch.stack([data[i + 1:i + 1 + BLOCK_SIZE] for i in starts])

    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    out = {}
    model.eval()

    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split, train_data, val_data)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()

    model.train()
    return out


def main():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)

    tok, train_data, val_data = load_data()

    print("device:", DEVICE)
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    print("vocab size:", tok.vocab_size)
    print("train tokens:", len(train_data))
    print("val tokens:", len(val_data))

    model = GPT(CFG).to(DEVICE)
    print("params:", sum(p.numel() for p in model.parameters()))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.95),
        weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    start_time = time.time()

    for step in range(MAX_STEPS):
        xb, yb = get_batch("train", train_data, val_data)

        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if step % 100 == 0 or step == MAX_STEPS - 1:
            elapsed = time.time() - start_time
            print(f"step {step:4d}/{MAX_STEPS} | loss {loss.item():.4f} | {elapsed:.1f}s")

        if step % EVAL_EVERY == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(
                f"step {step:4d} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f}"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                CKPT_DIR.mkdir(exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "step": step,
                        "val_loss": best_val_loss,
                        "config": asdict(CFG),
                    },
                    CKPT_PATH,
                )
                print(f"  saved best checkpoint: {CKPT_PATH}")

    # 训练结束后，加载验证集最好的模型再生成
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(
        f"loaded best checkpoint: step={ckpt['step']}, "
        f"val_loss={ckpt['val_loss']:.4f}"
    )

    context = torch.tensor(
        [tok.encode("ROMEO: ")],
        dtype=torch.long,
        device=DEVICE,
    )
    out = model.generate(
        context,
        max_new_tokens=200,
        temperature=0.8,
        top_k=50,
    )
    sample = tok.decode(out[0].tolist())

    SAMPLE_FILE.parent.mkdir(exist_ok=True)
    SAMPLE_FILE.write_text(sample, encoding="utf-8")

    print("\n--- generated sample ---\n")
    print(sample)
    print("\nbest val loss:", best_val_loss)


if __name__ == "__main__":
    main()
```

---

## 2. 代码怎么读

### `load_data()`

- 读取 TinyShakespeare 全文；
- 读取 Day 1 保存的 `tokenizer.json`；
- 按 90/10 切分；
- 把文本编码成整数 token；
- 返回 tokenizer、训练 token、验证 token。

### `get_batch()`

```python
starts = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
```

随机选 batch 个起点。

```python
x = torch.stack([data[i:i + BLOCK_SIZE] for i in starts])
y = torch.stack([data[i + 1:i + 1 + BLOCK_SIZE] for i in starts])
```

- `x` 是输入；
- `y` 是右移一位的目标；
- 模型学习“看到 `x` 的第 t 个字符，预测下一个字符”。

### `estimate_loss()`

- `model.eval()` 关闭 dropout；
- `torch.no_grad()` 不建计算图；
- 在 train 和 val 上各取 `EVAL_ITERS` 个 batch；
- 求平均 loss；
- 结束后 `model.train()` 切回训练模式。

### 训练循环

```python
_, loss = model(xb, yb)
```

只训练时不需要 logits，用 `_` 忽略。

```python
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
optimizer.step()
```

标准顺序：清梯度 → 反向传播 → 梯度裁剪 → 更新参数。

### checkpoint

```python
{
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step": step,
    "val_loss": best_val_loss,
    "config": asdict(CFG),
}
```

保存模型、优化器、训练步数、验证 loss 和配置。Day 4 做 SFT 时可以直接加载 `model_state_dict`。

---

## 3. 先跑 50 步 smoke test

把 `MAX_STEPS = 2000` 临时改成：

```python
MAX_STEPS = 50
```

运行：

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe train.py
```

预期看到：

```text
device: cuda
gpu: NVIDIA GeForce RTX 3060 Laptop GPU
vocab size: 65
train tokens: 1003854
val tokens: 111540
params: 3186432
step    0/50 | loss 4.3... 
step    0 | train 4.1... | val 4.1...
  saved best checkpoint: ...
...
loaded best checkpoint: step=..., val_loss=4.0...
```

注意：

- 初始 loss 约 `ln(65) ≈ 4.17`；
- 50 步后 loss 应该已经开始下降；
- 生成文本仍然比较乱，正常。

---

## 4. 跑完整训练

把 `MAX_STEPS` 改回：

```python
MAX_STEPS = 2000
```

再运行：

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe train.py
```

预期：

- 训练过程中 loss 持续下降；
- val loss 低于 4.17，并逐步收敛；
- 每 250 步验证一次；
- 验证 loss 最低时覆盖保存 `checkpoints/day3_gpt.pt`；
- 训练结束后加载最佳 checkpoint 生成 200 个字符。

先跑完 2000 步再看结果；不要一开始就盲目增加步数。

---

## 5. 常见问题

### loss 一直是 4.17 附近

检查：

- `y` 是否右移了一位；
- 是否真正调用了 `loss.backward()` 和 `optimizer.step()`；
- `x`、`y` 是否在同一个设备上；
- 学习率是否太小。

### loss 变成 NaN

把学习率从 `3e-4` 降到 `1e-4`，确认梯度裁剪已经启用。

### CUDA out of memory

把 `BATCH_SIZE` 从 32 改成 16；仍然不行就改成 8。

### OpenBLAS 内存错误

每次运行前设置：

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
```

### 生成结果还是乱码

先确认验证 loss 是否明显低于 4.17。loss 降不下来，生成一定不好；loss 降下来但生成仍差，检查是否加载了最佳 checkpoint。

---

## 6. 完成后

确认以下文件存在：

```text
train.py
checkpoints/day3_gpt.pt
samples/day3_sample.txt
```

然后提交：

```powershell
git status
git add train.py notes/day3_plan.md notes/day3_training_tutorial.md samples/day3_sample.txt
git commit -m "day3: add training loop, checkpoint and sample"
git push
```

`checkpoints/` 已被 `.gitignore` 排除；不要提交大模型文件。

Day 3 完成后，Day 4 才进入 SFT。
