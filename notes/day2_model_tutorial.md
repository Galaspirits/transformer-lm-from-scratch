# Day 2：`model.py` 带学教程

> 目标：写出一个能跑通的 Decoder-only Transformer。  
> 今天不训练，只做：**前向、形状测试、因果测试、随机权重生成**。

---

## 0. 整体结构

```text
idx (B,T)
  → tok_emb (B,T,D)
  → dropout
  → Block × n_layers
  → final RMSNorm
  → lm_head
  → logits (B,T,vocab_size)
```

一个 Block：

```text
x = x + Attention(RMSNorm(x))
x = x + FFN(RMSNorm(x))
```

Attention 内部：

```text
x → qkv → split → reshape → RoPE(q,k)
  → q @ k^T / sqrt(d_k) → mask → softmax → @v
  → concat heads → out_proj
```

---

## 1. Config

```python
from dataclasses import dataclass

@dataclass
class Config:
    vocab_size: int = 65
    context_length: int = 128
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024          # 4 * d_model
    dropout: float = 0.1
    rope_theta: float = 10000.0
```

`d_k = d_model // n_heads = 64`。

---

## 2. RMSNorm

LayerNorm 会减均值、除标准差；RMSNorm 只做均方根缩放，更简单，训练也稳定。

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):
        # x: (..., d_model)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight
```

要点：

- 在最后一维（特征维）上求均方；
- `keepdim=True` 才能广播；
- `weight` 是可学习参数，初始化为 1。

测试：

```python
x = torch.randn(2, 8, 256)
assert RMSNorm(256)(x).shape == (2, 8, 256)
```

---

## 3. FFN

每个 token 独立过一个两层 MLP：

```python
class FFN(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))
```

- 先放大到 `4 * d_model`，再缩回来；
- GELU 是非线性激活；
- `x` 形状 `(B,T,D)`，输出还是 `(B,T,D)`。

---

## 4. RoPE（旋转位置编码）

Attention 本身不知道顺序，RoPE 给 Q/K 的每一对维度加一个“旋转角度”。

### 4.1 预计算 cos/sin

```python
def precompute_rope_freqs(d_k: int, max_seq_len: int, theta: float = 10000.0):
    # d_k 必须是偶数
    freqs = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)          # (max_seq_len, d_k/2)
    return freqs.cos(), freqs.sin()        # 每个 (max_seq_len, d_k/2)
```

### 4.2 应用旋转

这里用“前后半拆分”的风格：

```python
def apply_rope(x, cos, sin):
    # x: (B, H, T, d_k)
    # cos/sin: (T, d_k/2)
    d_k = x.size(-1)
    x1 = x[..., : d_k // 2]
    x2 = x[..., d_k // 2 :]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)
```

要点：

- 只对 Q、K 做 RoPE，**不要对 V 做**；
- `cos/sin` 形状 `(T, d_k/2)`，会自动广播到 `(B,H,T,d_k/2)`；
- RoPE 是旋转，所以**不改变向量的范数**。

测试：

```python
q = torch.randn(2, 4, 8, 64)
cos, sin = precompute_rope_freqs(64, 8)
q_rot = apply_rope(q, cos, sin)
assert q_rot.shape == q.shape
assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)
```

---

## 5. CausalSelfAttention

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_k = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

        mask = torch.triu(
            torch.ones(cfg.context_length, cfg.context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("mask", mask, persistent=False)
        cos, sin = precompute_rope_freqs(self.d_k, cfg.context_length, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x)                     # (B,T,3D)
        q, k, v = qkv.split(D, dim=-1)         # 三个 (B,T,D)

        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B,H,T,d_k)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        q = apply_rope(q, self.cos[:T], self.sin[:T])
        k = apply_rope(k, self.cos[:T], self.sin[:T])

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B,H,T,T)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        att = torch.softmax(scores, dim=-1)                        # (B,H,T,T)
        att = self.dropout(att)

        out = att @ v                                             # (B,H,T,d_k)
        out = out.transpose(1, 2).contiguous().view(B, T, D)      # (B,T,D)
        return self.out_proj(out)
```

要点：

- `qkv` 一次算完，再 split；
- `view + transpose` 把头拆出来；
- `mask` 用 `register_buffer`，会自动跟着模型搬到 GPU；
- `mask` 在 softmax 之前；
- `transpose` 后 `view` 之前要 `.contiguous()`。

---

## 6. Block

```python
class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = FFN(cfg)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
```

这是 **pre-norm** 结构：

```text
先归一化 → 再过子层 → 残差相加
```

---

## 7. GPT

```python
class GPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)          # (B,T,D)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.lm_head(x)       # (B,T,vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss
```

要点：

- `idx` 是 token id，不是 one-hot；
- `lm_head` 输出每个位置的词表 logits；
- 训练时传 `targets`，算交叉熵；今天可以只传 `idx` 看 loss 是否为 `None`。

---

## 8. generate

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -self.cfg.context_length:]   # 裁剪上下文
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / temperature         # 只取最后一个位置
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, idx_next], dim=1)
    return idx
```

今天随机权重生成的结果会是乱码，**正常**；Day 3 训练后才会变好。

---

## 9. 今天必须写的测试

```python
# 1) shape
cfg = Config()
model = GPT(cfg)
idx = torch.randint(0, cfg.vocab_size, (2, 8))
logits, loss = model(idx)
assert logits.shape == (2, 8, cfg.vocab_size)
assert loss is None

# 2) causal mask：改最后一个 token 不应改变前面位置的 logits
model.eval()
idx1 = torch.randint(0, cfg.vocab_size, (2, 8))
idx2 = idx1.clone()
idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
with torch.no_grad():
    logits1, _ = model(idx1)
    logits2, _ = model(idx2)
assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5)

# 3) generation
out = model.generate(idx[:, :1], max_new_tokens=5)
assert out.shape == (2, 6)

# 4) RoPE norm
q = torch.randn(2, 4, 8, 64)
cos, sin = precompute_rope_freqs(64, 8)
q_rot = apply_rope(q, cos, sin)
assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)

# 5) 参数量
n_params = sum(p.numel() for p in model.parameters())
print(f"params: {n_params/1e6:.2f}M")
```

---

## 10. 常见坑

1. `view` 前忘记 `contiguous`；
2. mask 加在 softmax 之后；
3. softmax 用错维度；
4. RoPE 对 V 也做了（只对 Q/K）；
5. 因果测试忘了 `model.eval()`，dropout 导致结果不稳定；
6. `generate` 忘了裁剪 `context_length`；
7. `cos/sin` 长度不够，`T > context_length` 会报错。

---

## 11. 今日理解题

1. 为什么 Attention 里要拆成多头？`d_k` 是多少？
2. 为什么残差连接是 `x + f(x)`，而不是 `f(x)`？
3. RMSNorm 和 LayerNorm 的差别？
4. RoPE 为什么只加在 Q/K 上，不加在 V 上？
5. 因果测试为什么能验证 mask 写对了？

---

## 12. 完成后

```powershell
git add .
git commit -m "day2: model implementation and tests"
git push
```

Day 3 才会开始真正的训练（读数据、算 loss、反向传播）。
