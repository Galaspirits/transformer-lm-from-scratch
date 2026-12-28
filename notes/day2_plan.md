# Day 2 带学规划：写出可运行的 `model.py`

**日期：** Day 2  
**目标：** 用 PyTorch 实现一个 Decoder-only Transformer 的最小可运行版本，并跑通 shape / 因果 mask / RoPE / 生成测试。

> 今天**不训练模型**、不碰 SFT/LoRA。Day 2 只负责：**模型能前向、能生成、能通过单元测试**。

---

## 一、今天的最终交付物

```text
model.py            # 模型实现
day2_test.py        # 你写的测试脚本
notes/day2_notes.md # 今天的学习笔记（可选）
```

`model.py` 包含：

- `Config`：模型超参数
- `RMSNorm`
- `FFN`
- `precompute_rope_freqs` / `apply_rope`
- `CausalSelfAttention`
- `Block`
- `GPT`
- `generate`

---

## 二、今天的时间安排（约 4–5 小时）

| 时间 | 任务 | 产出 | 检查点 |
|---|---|---|---|
| 0:00–0:20 | 读 `notes/day2_model_tutorial.md`，建 `model.py` 和 `Config` | 文件骨架 | 知道 B/T/D/H/d_k 含义 |
| 0:20–0:50 | 写 `RMSNorm` + `FFN` | 两个模块 | 输入 `(2,8,256)` → 输出仍是 `(2,8,256)` |
| 0:50–1:30 | 写 RoPE：`precompute_rope_freqs` + `apply_rope` | 位置编码 | `q_rot` 的范数 ≈ 原 `q` 的范数 |
| 1:30–2:45 | 写 `CausalSelfAttention` | 多头注意力 | `scores` 是 `(B,H,T,T)`；输出 `(B,T,D)` |
| 2:45–3:20 | 写 `Block` + `GPT` | 完整模型 | `logits` 是 `(B,T,65)` |
| 3:20–3:50 | 写 `day2_test.py` | 测试 | 因果测试通过：改最后一个 token 不影响前面位置的 logits |
| 3:50–4:10 | 写 `generate` | 生成函数 | 输出长度增加；token 在 0–64 之间 |
| 4:10–4:30 | 记笔记、提交代码 | commit/push | `git log` 有一条新提交 |

> 如果只有 2–3 小时：先完成到 `CausalSelfAttention`，`Block/GPT/generate` 放第二天。不要为了赶进度抄代码。

---

## 三、推荐阅读顺序

1. `notes/day1_attention_tutorial.md`：Q/K/V、scores 形状、causal mask、softmax 维度、多头；
2. `notes/day2_model_tutorial.md`：今天的实现顺序和代码骨架；
3. 只读你当前要写的那一节，不要一次看完再写。

---

## 四、模型配置（3060 6GB）

```python
@dataclass
class Config:
    vocab_size: int = 65
    context_length: int = 128
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 4 * 256
    dropout: float = 0.1
    rope_theta: float = 10000.0
```

- `d_k = d_model / n_heads = 64`；
- 约 3.2M 参数（embedding + 4 层 Block + lm_head）；
- 6GB 显存足够做前向和后续训练（训练时用 batch 4–8 + 梯度累积）。

---

## 五、今日代码结构

```text
model.py
├─ Config
├─ RMSNorm
├─ FFN
├─ precompute_rope_freqs
├─ apply_rope
├─ CausalSelfAttention
├─ Block
├─ GPT
└─ generate
```

### 数据流

```text
idx (B,T)
  → tok_emb (B,T,D)
  → dropout
  → Block × N
  → final norm
  → lm_head (B,T,65)
```

### 一个 Block

```text
x = x + Attention(RMSNorm(x))
x = x + FFN(RMSNorm(x))
```

### Attention 内部

```text
x → qkv → reshape → RoPE(q,k) → q@kᵀ/√d_k → mask → softmax → @v → out_proj
```

---

## 六、每写完一个模块必须做的测试

```python
# RMSNorm / FFN
x = torch.randn(2, 8, 256)
assert rmsnorm(x).shape == (2, 8, 256)
assert ffn(x).shape == (2, 8, 256)

# RoPE
q = torch.randn(2, 4, 8, 64)
q_rot = apply_rope(q, cos, sin)
assert q_rot.shape == q.shape
assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)

# Attention
x = torch.randn(2, 8, 256)
out = attn(x)
assert out.shape == (2, 8, 256)

# GPT
idx = torch.randint(0, 65, (2, 8))
logits, loss = model(idx)
assert logits.shape == (2, 8, 65)
assert loss is None

# 因果性
# 两个输入只有最后一个 token 不同：
# 前面位置的 logits 必须完全一样
```

---

## 七、最常见的坑

1. **shape 不对**：`q/k/v` 要用 `.view(B,T,H,d_k).transpose(1,2)` 变成 `(B,H,T,d_k)`；
2. **mask 加错**：mask 在 softmax 之前；未来位置用 `-inf`，不是 0；
3. **softmax 方向**：`dim=-1`，对每个 query 在所有 key 上归一化；
4. **RoPE 形状**：`cos/sin` 是 `(T, d_k/2)`，要能和 `(B,H,T,d_k/2)` 广播；
5. **模型没有 `.eval()`**：做因果测试时 dropout 要关闭，否则结果不稳定；
6. **生成时没裁剪上下文**：`idx_cond = idx[:, -context_length:]`；
7. **忘记 `torch.no_grad()` / `inference_mode`**：生成会占显存。

---

## 八、今天的验收标准

- [ ] `model.py` 能被 `import`；
- [ ] `logits.shape == (B, T, 65)`；
- [ ] 因果测试通过；
- [ ] `generate` 能生成新 token；
- [ ] 能解释每个模块的输入输出形状；
- [ ] 本地 commit（有 GitHub 就 push）。

---

## 九、今天不要做

- 不训练（Day 3）；
- 不写 SFT（Day 4）；
- 不写 LoRA（Day 5）；
- 不急着调参/加复杂度；
- 不复制整份代码而不测试。

**Day 2 的成功标准不是“写完很多代码”，而是“每个模块都能讲清形状，并且测试通过”。**
