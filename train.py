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
SAMPLE_FILE = ROOT /"samples" / "day3_sample.txt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 8  # 当前机器显存/内存较紧，先用 8；关闭其他程序后可尝试 16 或 32
EVAL_EVERY = 250
EVAL_ITERS = 50
MAX_STEPS = 2000  # 第一次先改成50，跑通后再改回2000；
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
SEED =1337

CFG = Config()
BLOCK_SIZE = CFG.context_length

def load_data():  #函数内部：把文本变成数字
    text = DATA_FILE.read_text(encoding="utf-8") #用UTF-8编码把tinyshakespeare.txt的全部内容一次性读进来，存成一个大字符串text。
    tokenizer = CharTokenizer.load(TOKENIZER_FILE) # 读取之前保存好的tokenizer.json，恢复一个字符级分词器（CharTokenizer对象），里面有stoi和itos映射表。

    split = int(len(text) * 0.9) # 将数据集按9:1的比例分割为训练集和验证集
    train_text = text[:split] # 取前90%作为训练集
    val_text = text[split:] # 取后10%作为验证集

    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    return tokenizer,train_data,val_data 

def get_batch(split,train_data,val_data):  #函数内部：从训练集或验证集中随机采样一个batch
    data = train_data if split=="train" else val_data  #根据split参数选择训练集或验证集
    starts=torch.randint(len(data)-BLOCK_SIZE,(BATCH_SIZE,))  #随机生成BATCH_SIZE个起始索引，范围是[0,len(data)-BLOCK_SIZE)，保证采样的序列不会越界

    x=torch.stack([data[i:i+BLOCK_SIZE] for i in starts])  #根据起始索引采样BLOCK_SIZE长度的序列，堆叠成一个batch，形状[BATCH_SIZE,BLOCK_SIZE]
    y=torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in starts])  #目标序列是输入序列右移一位，形状[BATCH_SIZE,BLOCK_SIZE]
   
    return x.to(DEVICE),y.to(DEVICE)  #把x和y移动到指定设备（CPU或GPU）上，并返回

@torch.no_grad()  #装饰器，表示在这个函数里不需要计算梯度，节省显存和计算资源
def estimate_loss(model, train_data, val_data):
    out ={}
    model.eval()  #设置模型为评估模式，关闭dropout等训练专用操作

    for split in ["train","val"]:  #对训练集和验证集分别计算损失
        losses= torch.zeros(EVAL_ITERS)  #创建一个长度为EVAL_ITERS的张量，用于存储每次评估的损失
        for k in range(EVAL_ITERS):  #循环EVAL_ITERS次，每次采样一个batch计算损失
            x,y=get_batch(split,train_data,val_data)  #获取一个batch的输入x和目标y
            _,loss=model(x,y)  #前向传播，得到logits和损失
            losses[k]=loss.item()  #把损失值存入losses张量
        out[split]=losses.mean().item()  #计算平均损失，并存入out字典

    model.train()  #恢复模型为训练模式
    return out  #返回训练集和验证集的平均损失

def main():
    torch.manual_seed(SEED)  #设置随机种子，保证实验可复现
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)  #如果有GPU，也设置GPU的随机种子

    tok,train_data,val_data=load_data()  #加载数据，得到tokenizer、训练集和验证集

    print("device:",DEVICE)
    if torch.cuda.is_available():
        print("gpu:",torch.cuda.get_device_name(0))  #打印GPU名称
    print("vocab size:",tok.vocab_size)  #打印词表大小
    print("train tokens:",len(train_data))
    print("val tokens:",len(val_data))

    model=GPT(CFG).to(DEVICE)  #创建GPT模型，并移动到指定设备上
    print("params:",sum(p.numel() for p in model.parameters()))

    optimizer=torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9,0.95),
        weight_decay=WEIGHT_DECAY,
    )  #创建AdamW优化器，设置学习率和权重衰减

    best_val_loss=float("inf")  #初始化最佳验证损失为无穷大
    start_time=time.time()  #记录训练开始时间

    for step in range(MAX_STEPS):  #循环训练MAX_STEPS步
        xb,yb = get_batch("train",train_data,val_data)  #获取一个训练batch

        _,loss=model(xb,yb)  #前向传播，得到logits和损失

        optimizer.zero_grad(set_to_none=True)  #清空梯度，避免梯度累加
        loss.backward()  #反向传播，计算梯度
        torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP)  #梯度裁剪，防止梯度爆炸
        optimizer.step()  #更新参数

        if step % 100 == 0 or step == MAX_STEPS - 1:  #每100步或最后一步打印训练信息
            elapsed = time.time() - start_time  #计算已用时间
            print(f"step {step:4d}/{MAX_STEPS} | loss {loss.item():.4f} | {elapsed:.2f}s")

        if step % EVAL_EVERY == 0 or step == MAX_STEPS - 1:  #每EVAL_EVERY步或最后一步进行评估
            losses = estimate_loss(model,train_data,val_data)  #计算训练集和验证集的平均损失
            print(f"step {step:4d} | train {losses['train']:.4f} | val {losses['val']:.4f}")

            if losses["val"] < best_val_loss:  #如果当前验证损失比最佳验证损失更好
                best_val_loss = losses["val"]  #更新最佳验证损失
                CKPT_DIR.mkdir(exist_ok=True)  #创建检查点目录，如果不存在
                torch.save(
                    {
                     "model_state_dict": model.state_dict(),  #保存模型参数
                     "optimizer": optimizer.state_dict(),  #保存优化器状态
                     "step": step,  #保存当前训练步数
                     "val_loss": best_val_loss,  #保存最佳验证损失
                     "config": asdict(CFG),  #保存模型配置
                    },
                    CKPT_PATH,  #保存路径
                )
                print(f" saved best checkpoint:{CKPT_PATH}")

    # 训练结束后，加载验证集最好的模型再生成
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE,weights_only = False)  #加载最佳检查点
    model.load_state_dict(ckpt["model_state_dict"])  #恢复模型参数 
    model.eval()  #设置模型为评估模式

    print(
        f"loaded best checkpoint: step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f}"
    )

    context = torch.tensor(
        [tok.encode("ROMEO: ")],
        dtype=torch.long,
        device=DEVICE,
    )

    out = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=50)  #生成文本
    sample = tok.decode(out[0].tolist())  #把生成的token id解码为文本

    SAMPLE_FILE.parent.mkdir(exist_ok=True)  #创建samples目录，如果不存在
    SAMPLE_FILE.write_text(sample, encoding="utf-8")  #把生成的文本

    print("\n--- generated sample ---\n")
    print(sample)
    print("\nbest val loss:", best_val_loss)

if __name__ == "__main__":
    main()  #调用main函数，开始训练和生成