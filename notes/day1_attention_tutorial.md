# Day 1：Attention 小白教程（详细原理版）

> `notes/day1_attention.md` 是自测题，这份是配套讲解。先读这份，再合上它写答案。

---

## 0. 一句话

**Attention（注意力）就是：每个 token 都去看其他 token，按“相关程度”把信息加权汇总过来。**

---

## 1. 为什么需要 attention？

语言不是一个个孤立的词。比如：

```text
小猫 坐在 垫子 上，因为 它 累了。
```

读到“它”时，模型需要知道“它”指“小猫”，而不是“垫子”。

- RNN（循环神经网络）要一个词一个词往后传，长距离信息容易丢，而且不能并行；
- Attention 让每个位置**直接看所有位置**，可以并行，也更容易学到长距离关系。

Transformer 的核心就是 attention。

---

## 2. Q / K / V 是什么？

这是 attention 最核心的三个概念。用“查资料”类比：

| 符号 | 英文 | 类比 | 作用 |
|---|---|---|---|
| Q | Query | 你搜索时输入的关键词 | 我现在想找什么信息 |
| K | Key | 每本书的标题/标签 | 每个 token 能提供什么信息 |
| V | Value | 书里的正文内容 | 每个 token 的真实内容 |

举个例子：读到 “sat” 时：

- “sat” 的 **Q** 想找“谁坐在什么上面”；
- 每个 token 的 **K** 是它们的“身份标签”；
- Q 和每个 K 做相似度计算，得到一组分数；
- 分数经过 softmax 变成权重；
- 用这些权重去加权 V，就得到“sat”需要的上下文信息。

Q / K / V 都是从输入 X 通过三个可学习的线性层得到的：

```text
Q = X W_Q
K = X W_K
V = X W_V
```

W_Q / W_K / W_V 是模型训练时学出来的参数。

### 2.5 一个 2-token 的玩具例子

假设只有两个 token：`"cat"` 和 `"sat"`。为了只演示“加权汇总”，先假装它们的 Q/K/V 已经算好了（真实中由模型学出来）：

```text
"sat" 的 Q = [1, 0]
"cat" 的 K = [1, 0]，V = [0.2, 0.8]
"sat" 的 K = [0, 1]，V = [0.9, 0.1]
```

现在用 `"sat"` 的 Q 去问所有 token 的 K：

```text
和 "cat" 的相似度：Q·K = 1*1 + 0*0 = 1
和 "sat" 的相似度：Q·K = 1*0 + 0*1 = 0
```

softmax 把分数变成权重：

```text
softmax([1, 0]) ≈ [0.731, 0.269]
```

意思是：`"sat"` 对 `"cat"` 的注意力约 73%，对自己约 27%。

最后用权重去加权 V：

```text
output = 0.731 * [0.2, 0.8] + 0.269 * [0.9, 0.1]
       ≈ [0.388, 0.612]
```

**解释：** `"sat"` 更关注 `"cat"`，所以 `"cat"` 的 V 权重更大；输出向量里就混入了更多 `"cat"` 的信息。

真实模型里 Q/K/V 是学出来的向量，这里只是用两个 token 演示“相似度 → softmax → 加权 V”这条链路。

---

## 3. 公式：scaled dot-product attention

先看流程图：

```text
X (B,T,D)
├─ W_Q → Q ─┐
├─ W_K → K ─┼→ Q @ K^T / sqrt(d_k) → scores → + causal mask → softmax(dim=-1) → weights
└─ W_V → V ───────────────────────────────────────────────────────────────────────┘
                                                                                       ↓
                                                                              weights @ V
                                                                                       ↓
                                                                         (B,H,T,d_k) → 拼接 → (B,T,D) → W_O
```

公式：

```text
scores = Q K^T / sqrt(d_k)
weights = softmax(scores, dim=-1)
output = weights V
```

一步步解释：

1. `Q K^T`：每个 Q 和每个 K 做点积，得到“相似度分数”；
2. `/ sqrt(d_k)`：缩放，防止分数太大（后面解释）；
3. `softmax`：把分数变成概率权重，每行加起来等于 1；
4. `weights @ V`：按权重把 V 汇总。

### 形状（非常重要）

假设：

- batch size = `B`
- 序列长度 = `T`
- 向量维度 = `D`
- 头数 = `H`
- 每个头的维度 = `d_k = D / H`

那么：

| 变量 | 形状 |
|---|---|
| 输入 X | `(B, T, D)` |
| Q / K / V | `(B, H, T, d_k)` |
| scores | `(B, H, T, T)` |
| weights（softmax 后） | `(B, H, T, T)` |
| 每个头的输出 | `(B, H, T, d_k)` |
| 拼接所有头 | `(B, T, D)` |
| 最终输出（经过 W_O） | `(B, T, D)` |

如果不分头（单头）：

```text
Q/K/V: (B, T, D)
scores: (B, T, T)
output: (B, T, D)
```

### 3.5 代码里就是这几行

Attention 的数学公式写成 PyTorch 代码，核心只有四行：

```python
scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)   # 相似度 + 缩放
scores = scores.masked_fill(mask, float("-inf"))     # causal mask（可选）
weights = softmax(scores, dim=-1)                    # 权重
out = weights @ v                                    # 加权汇总
```

Day 2 我们会用 `nn.Linear` 生成 `q / k / v`，再写这四行。它不是藏在 PyTorch 里的黑盒；PyTorch 也提供了现成的 `nn.MultiheadAttention`，但本项目为了理解，会自己写。

### 3.6 softmax 到底沿哪个维度？（Q5 详解）

先只看一个头、一个 batch 的情况，`scores` 是一个 `T × T` 矩阵。

**行 = query（谁在提问），列 = key（被看的对象）。**

例如 `T = 3`：

```text
scores =
[[ 1.0,  0.0, -1.0],     ← query 0 对 key 0,1,2 的分数
 [ 0.5,  0.5,  0.0],     ← query 1 对 key 0,1,2 的分数
 [ 2.0,  1.0,  0.0]]     ← query 2 对 key 0,1,2 的分数
```

对**每一行**做 softmax：

```text
[[0.6652, 0.2447, 0.0900],
 [0.3837, 0.3837, 0.2327],
 [0.6652, 0.2447, 0.0900]]
```

这时：

```text
每一行加起来 = 1
```

意思是：**每个 query 把 100% 的注意力分配给所有 key。**

```text
row sums = [1, 1, 1]
col sums = [1.7141, 0.8731, 0.4128]   # 列不一定为 1
```

在 PyTorch 里：

```python
weights = torch.softmax(scores, dim=-1)
```

`scores` 形状是 `(B, H, T, T)` 时：

- `dim=0` 是 batch；
- `dim=1` 是 head；
- `dim=2` 是 query；
- `dim=3`（也就是 `dim=-1`）是 key。

所以 `softmax(dim=-1)` 是对**最后一个维度（key）**做归一化；等价于“对每个 query 的那一行做 softmax”。

代码验证：

```python
weights.sum(dim=-1)   # 每个 (b, h, query) 的 T 个权重加起来 = 1
```

**为什么不是 `dim=2`（query 维度）？**

因为那样会变成：

> 每个 key 在所有 query 上归一化

这不符合 attention 的语义。Attention 要的是：

> 每个 query 在所有 key 上归一化。

B 和 H 是 batch/head 维度，不参与 softmax；每个 `(b, h)` 独立做。

---

## 4. 为什么要除以 `sqrt(d_k)`？

假设 Q 和 K 的每个分量大约是均值 0、方差 1 的随机数。

它们的点积：

```text
q · k = q1*k1 + q2*k2 + ... + q_dk*k_dk
```

有 `d_k` 项相加，方差会随 `d_k` 增大。`d_k` 越大，点积的绝对值可能越大。

如果分数太大：

- softmax 会变得非常“尖”，几乎全压在一个位置；
- 其他位置的权重接近 0；
- 梯度也会变得很小，训练不稳定。

除以 `sqrt(d_k)` 后，点积的方差大约回到 1，softmax 不会过度饱和，梯度更健康。

**一句话：缩放是为了让 softmax 的输入处在合适范围，训练更稳定。**

---

## 5. 为什么要 causal mask？

Decoder-only 模型在做的是：

```text
根据前 t 个 token，预测第 t+1 个 token
```

所以预测第 t 个位置时，**只能看位置 ≤ t 的 token，不能看未来**。

如果不加 mask，模型就能看到第 t+1 个 token，训练时直接“抄答案”，loss 会很低，但生成时未来还不存在，模型就废了。

### 怎么做？

在 softmax 之前，把“未来位置”的分数加上 `-inf`：

```text
T = 4 时，mask 矩阵大概是：

[[  0, -inf, -inf, -inf],
 [  0,    0, -inf, -inf],
 [  0,    0,    0, -inf],
 [  0,    0,    0,    0]]
```

加上去后，softmax 会把这些位置变成 0，模型就看不到未来了。

代码里通常这样写：

```python
T = x.size(1)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
# diagonal=1：严格上三角（不含对角线）为 True，也就是“未来位置”
scores = scores.masked_fill(mask, float("-inf"))
```

`mask` 形状是 `(T, T)`，`scores` 是 `(B, H, T, T)`，会自动广播到每个 batch/head。

注意：**不要用 `scores + 0` 来“遮挡”**，因为 softmax(0) 不是 0；必须让未来位置的分数变成 `-inf`（或一个非常大的负数），softmax 后才会变成 0。

这就是 **causal mask（因果掩码）**。

---

## 6. 多头注意力（multi-head）是什么？

把 `D` 维拆成 `H` 个头，每个头只处理 `d_k = D / H` 维。

例如 `D = 256, H = 4`，每个头 `d_k = 64`。

每个头都有自己独立的 `W_Q / W_K / W_V` 投影，因此可以学到不同的“关注方式”：

- 有的头关注语法关系；
- 有的头关注指代关系；
- 有的头关注局部相邻词；
- 有的头关注长距离依赖。

最后把所有头的结果拼回 `D` 维，再乘一个输出矩阵 `W_O`。

**为什么不用一个大头？**

- 多头提供多个不同的子空间/视角；
- 每个头维度更小，计算量差不多；
- 表达能力更强。

参数量（忽略 bias）：

```text
Q/K/V/O 四个投影，每个 D×D
总参数量 ≈ 4 * D^2
```

多头只是把这 `D^2` 拆成 `H` 份，不会让参数量爆炸。

---

## 7. Attention 不知道顺序

Attention 本身对位置是“不敏感”的：

```text
"dog bites man"
"man bites dog"
```

如果没有位置编码，模型很难区分顺序。

所以需要**位置编码**。GPT 常用的是 **RoPE（旋转位置编码）**，Day 2 会实现。

---

## 8. Attention 在整个 Transformer block 里的位置

一个 decoder block 大致是：

```text
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

其中：

- **Residual（残差）**：`x + ...`，让梯度更容易传；
- **LayerNorm / RMSNorm**：归一化，训练更稳；
- **FFN**：每个 token 独立过一个小 MLP，做非线性变换；
- **Attention**：token 之间交换信息。

GPT 是 decoder-only，所以堆叠很多这样的 block。

---

## 9. 5 道 attention 自测题的理解要点

### Q1. 输入输出形状？

- Q/K/V：`(B, H, T, d_k)`
- scores：`(B, H, T, T)`
- 每个头输出：`(B, H, T, d_k)`
- 拼接后：`(B, T, D)`
- 单头时把 H 去掉，即 `(B, T, D)` / `(B, T, T)`。

### Q2. 为什么 causal mask？

- decoder-only 只能看过去，不能看未来；
- 不加 mask 就是“看答案作弊”；
- 用上三角 `-inf` 遮住未来。

### Q3. 为什么除以 `sqrt(d_k)`？

- 点积方差随 `d_k` 增大；
- 分数太大会让 softmax 饱和、梯度变小；
- 缩放让数值稳定。

### Q4. 多头的意义？

- 多个头 = 多个子空间/视角；
- 每个头自己的 Q/K/V 投影；
- 拼接后用 W_O 融合；
- 表达力更强，计算量接近。

### Q5. softmax 沿哪个维度？

- `scores` 形状 `(B, H, T, T)`；
- 最后一个维度是“每个 query 对所有 key 的分数”；
- 所以 `softmax(dim=-1)`，每一行（每个 query）加起来等于 1。

---

## 10. 学习资源（按推荐顺序）

1. **3Blue1Brown — Attention in transformers, visually explained**  
   YouTube 搜标题即可，先看可视化直觉。

2. **Jay Alammar — The Illustrated Transformer**  
   https://jalammar.github.io/illustrated-transformer/  
   最经典的图解 Transformer。

3. **李沐《动手学深度学习》— 注意力机制 / Transformer**  
   https://zh.d2l.ai/chapter_attention-mechanisms/index.html  
   中文教材 + 视频，公式和代码都有。

4. **Andrej Karpathy — Let's build GPT: from scratch**  
   https://www.youtube.com/watch?v=kCc8FmEb1nY  
   对着代码写一遍，和本项目最接近。

5. **The Annotated Transformer**  
   https://nlp.seas.harvard.edu/annotated-transformer/  
   论文逐段配代码，适合写完代码后对照。

6. **Attention Is All You Need（原论文）**  
   https://arxiv.org/abs/1706.03762  
   最后再看，不要一上来就啃。

7. **LLM Visualization**  
   https://bbycroft.net/llm  
   交互式可视化，帮助理解矩阵和层级。

---

## 11. 建议学习顺序

```text
先看 3Blue1Brown 建立直觉
→ 看 Illustrated Transformer 理解结构
→ 看 D2L 的公式和代码
→ 写 Day 2 的 attention
→ 再看 Karpathy / Annotated Transformer 对照
→ 最后读原论文
```

**不要一上来读论文**。先有直觉，再看公式，最后看论文。
