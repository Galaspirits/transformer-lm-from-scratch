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



