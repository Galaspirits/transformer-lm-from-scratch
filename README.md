# transformer-lm-from-scratch

轻量级 Decoder-only Transformer 语言模型，从零实现、训练、SFT、LoRA。

**当前阶段：Day 1（环境 + 数据 + 字符级 tokenizer + attention 草稿）**

## 新手说明（先看这个）

- **这个项目在做什么**：用 PyTorch 自己实现一个小型 GPT（Decoder-only Transformer），用文本语料训练它“预测下一个字符”，再做 SFT 和 LoRA 微调。目标不是训练 ChatGPT，而是理解并做出一个能展示、能讲清楚的小模型。
- **uv 是什么**：Python 的“环境 + 包管理”工具。`uv venv` 建独立环境，`uv pip install` 装包。它和 conda 类似，但更轻更快。
- **语料是什么**：模型学习的文本数据。本项目先用 TinyShakespeare（约 1.1MB）做小练习，跑通流程后再换更大语料。
- **tokenizer 是什么**：把文字变成数字（模型只认识数字），以及把数字还原成文字。
- **脚手架是什么**：项目目录、README、脚本和自测题。它只是“起步框架”，不是已经装好的 Python/PyTorch 环境；环境需要你按下面命令创建。
- **自测问题是什么**：检查你“能不能讲清楚”，不是考试。答不上来就回去看代码/教程，答完再进入下一天。

**你来做**：建 venv、装 torch、跑 `env_check.py`、跑 `tokenizer.py`、写 5+5 道自测题、git commit/push。  
**已提供**：项目目录、README、`env_check.py`、`tokenizer.py`、数据下载脚本、TinyShakespeare、tokenizer 自测题、attention 自测题。

## Day 1 目标

1. 建好 Python 3.11 + PyTorch（GPU）环境；
2. 下载一个小语料（TinyShakespeare）；
3. 跑通字符级 tokenizer：编码 → 解码 → 损失/长度统计；
4. 写 5 个 tokenizer 自测问题 + 5 个 attention 自测问题（见 `notes/`）；
5. 把项目推到 GitHub（后面再加远程）。

> 本机是 RTX 3060 Laptop **6GB**。Day 1 只做环境与数据，不训练大模型；6GB 足够后面跑 5–10M 参数的小模型（需要 mixed precision + 小 batch/梯度累积）。

## 环境（Windows，推荐直接复制）

在项目目录下执行：

```powershell
cd "C:\Users\admin\Desktop\我一定能找到一份好工作的\transformer-lm-from-scratch"

# 1) 建 Python 3.11 虚拟环境（uv 已安装）
uv venv --python 3.11

# 2) 安装 PyTorch（CUDA 12.1 wheel；如果失败，去 pytorch.org 选 Windows + pip + CUDA 12.x 的命令）
uv pip install --python ".venv\Scripts\python.exe" torch --index-url https://download.pytorch.org/whl/cu121

# 3) 其他小依赖
uv pip install --python ".venv\Scripts\python.exe" numpy matplotlib tqdm

# 4) 验证 GPU
.venv\Scripts\python.exe env_check.py
```

预期看到：

```text
Python: 3.11.x
PyTorch: 2.x.x
CUDA available: True
GPU: NVIDIA GeForce RTX 3060 Laptop GPU
VRAM: 6.0 GB
matmul OK
```

如果 `CUDA available: False`：

- 确认安装的是 CUDA 版 torch，不是 CPU 版；
- 更新 NVIDIA 驱动；
- 或者先用远端服务器跑（本地只写代码）。

## 数据

```powershell
.venv\Scripts\python.exe data\download_tinyshakespeare.py
```

会下载到 `data/tinyshakespeare.txt`（约 1MB）。如果下载失败，先用 `data/sample.txt` 做冒烟测试。

## 字符级 tokenizer

```powershell
.venv\Scripts\python.exe tokenizer.py
```

预期输出：

```text
vocab size: ...
train chars: ...
val chars: ...
first 100 chars: ...
round-trip OK: True
```

## Day 1 交付物

- [ ] `env_check.py` 输出 CUDA available: True
- [ ] `data/tinyshakespeare.txt` 下载完成
- [ ] `tokenizer.py` 跑通，round-trip OK
- [ ] `notes/day1_tokenizer.md` 写完 5 个问题
- [ ] `notes/day1_attention.md` 写完 5 个问题
- [ ] GitHub 仓库建好，README 至少写“问题/方法/运行方式”

## Git

```powershell
git config user.name "你的名字"
git config user.email "你的邮箱"

git init
git add .
git commit -m "day1: env + data + char tokenizer"
git branch -M main
git remote add origin https://github.com/你的用户名/transformer-lm-from-scratch.git
git push -u origin main
```

`.gitignore` 已排除 `.venv/`、`data/*.txt`、`checkpoints/`、`runs/`。数据给下载脚本即可，不要上传大数据。

## 目录结构

```text
transformer-lm-from-scratch/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ env_check.py
├─ tokenizer.py
├─ data/
│  ├─ download_tinyshakespeare.py
│  └─ sample.txt
└─ notes/
   ├─ day1_tokenizer.md
   ├─ day1_tokenizer_tutorial.md
   ├─ day1_attention.md
   └─ day1_attention_tutorial.md
```

## 接下来（Day 2 预告）

实现 `model.py`：

- multi-head self-attention（Q/K/V、causal mask、softmax、dropout）
- RoPE
- RMSNorm/LayerNorm
- FFN（GELU/SwiGLU）
- 残差、embedding、LM head
- 先写 shape/掩码/RoPE 单元测试，再跑通前向和贪心生成
