# Day 3 带学规划：训练第一个字符级 GPT

**目标：** 写出 `train.py`，让 Day 2 的模型真正开始学习；跑完训练、保存 checkpoint，并能生成一段英文文本。

> 今天不做 SFT、不做 LoRA。Day 3 只负责：**把训练流程跑通，并确认 loss 真的在下降**。

---

## 一、今天的交付物

```text
train.py                    # 训练脚本
checkpoints/day3_gpt.pt     # 验证集 loss 最好的 checkpoint
samples/day3_sample.txt     # 训练后的生成样例
notes/day3_notes.md         # 学习笔记（可选）
```

`train.py` 负责：

- 读取 `data/tinyshakespeare.txt`；
- 读取 `tokenizer.json`；
- 按 90/10 划分训练/验证集；
- 随机采样 batch；
- 前向、交叉熵 loss、反向传播、AdamW 更新；
- 定期验证；
- 保存最佳 checkpoint；
- 训练后加载最佳模型并生成文本。

---

## 二、时间安排（约 3–4 小时）

| 时间 | 任务 | 检查点 |
|---|---|---|
| 0:00–0:20 | 读教程，确认数据和 tokenizer 能正常读取 | `tokenizer.json` 存在，vocab=65 |
| 0:20–0:50 | 写数据加载和 `get_batch` | `x`、`y` 形状都是 `(32, 128)`，且 `y` 是 `x` 向右移一位 |
| 0:50–1:20 | 写训练循环，先跑 50 步 smoke test | loss 从约 4.17 开始下降 |
| 1:20–2:30 | 跑完整 2000 步训练 | val loss 明显低于 4.17 |
| 2:30–3:00 | 加载最佳 checkpoint，生成样例 | 生成文本出现英文单词和句子结构 |
| 3:00–3:30 | 写笔记、commit、push | 工作区干净 |

> 第一次一定先用 50 步 smoke test。跑通后再把 `MAX_STEPS` 改回 2000。不要一上来就等 2000 步。

---

## 三、训练配置

沿用 Day 2 的 `Config`：

```python
vocab_size = 65
context_length = 128
d_model = 256
n_layers = 4
n_heads = 4
d_ff = 1024
dropout = 0.1
```

训练超参数：

```python
BATCH_SIZE = 32
BLOCK_SIZE = 128
MAX_STEPS = 2000
EVAL_EVERY = 250
EVAL_ITERS = 50
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED = 1337
```

模型参数量约 3.2M，RTX 3060 Laptop 6GB 足够。

---

## 四、数据流

```text
tinyshakespeare.txt
  → CharTokenizer.load("tokenizer.json")
  → encode → 整数 token
  → 90% train / 10% val
  → 随机取起点 i
  → x = data[i : i+128]
    y = data[i+1 : i+129]
  → x、y 形状 (B, 128)
  → GPT(x, y) → logits、loss
```

关键点：

- `x` 和 `y` 必须错开一位：`x` 的第 t 个 token 预测 `y` 的第 t 个 token；
- 训练和验证使用同一个 90/10 划分；
- tokenizer 只在训练集上拟合，不能看验证集。

---

## 五、今天必须写对的东西

### 1. 数据

- 使用 `tokenizer.json`，不要重新 `fit`；
- `train_data` 和 `val_data` 都是 `torch.long` 张量；
- `get_batch` 返回：

```text
x: (B, T)
y: (B, T)
```

### 2. 训练循环

顺序固定：

```python
logits, loss = model(xb, yb)
optimizer.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
```

### 3. 评估

- 评估前 `model.eval()`；
- 评估用 `with torch.no_grad()`；
- 评估后切回 `model.train()`；
- 验证集 loss 最低时保存 checkpoint。

### 4. checkpoint

至少保存：

```python
{
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step": step,
    "val_loss": best_val_loss,
    "config": asdict(cfg),
}
```

---

## 六、验收标准

- [ ] `train.py` 能运行，CUDA 可用；
- [ ] 50 步 smoke test 通过，loss 开始下降；
- [ ] 完整训练结束，val loss 明显低于 `ln(65) ≈ 4.17`；
- [ ] 生成文本出现英文单词和句子结构；
- [ ] `checkpoints/day3_gpt.pt` 存在，可加载；
- [ ] `samples/day3_sample.txt` 已生成；
- [ ] 代码已 commit/push。

> 今天的目标不是“loss 多低”，而是“训练流程正确、能复现、能保存、能生成”。

---

## 七、常见坑

1. **x/y 没错位**：如果 `y` 没有右移一位，模型学不到“下一个 token”；
2. **训练数据与 tokenizer 的 split 不一致**：tokenizer 用 90% 训练集拟合，训练脚本也要用同一个 split；
3. **评估忘了 `model.eval()`**：dropout 还开着，loss 会抖动；
4. **评估忘了 `torch.no_grad()`**：浪费显存；
5. **学习率太大**：loss 变成 NaN，先降到 `1e-4`；
6. **没有梯度裁剪**：偶尔梯度爆炸，`clip_grad_norm_(..., 1.0)`；
7. **OOM**：把 batch 从 32 降到 16，或序列长度从 128 降到 64；
8. **OpenBLAS 内存错误**：运行前设置 `$env:OPENBLAS_NUM_THREADS = "1"`；
9. **生成时忘了加载 checkpoint**：不要用初始化权重生成；
10. **训练时间太长**：第一次只跑 50 步确认流程，跑通后再跑完整训练。

---

## 八、今天不要做

- 不写 SFT（Day 4）；
- 不写 LoRA（Day 5）；
- 不做强化学习/世界模型实验；
- 不急着调大模型或调超参数；
- 不复制代码而不跑 smoke test。

**Day 3 的成功标准：`train.py` 能稳定跑完，val loss 下降，checkpoint 能保存并加载，生成结果不再是完全随机的乱码。**
