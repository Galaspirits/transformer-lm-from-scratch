import math #导入python标准数学库
from dataclasses import dataclass #导入dataclass装饰器，用来快速定义一个只存配置参数，不用手写的数据类

import torch #导入pytorch主库，张量、设备管理都靠它
import torch.nn as nn #Pytoch神经网络模块，线性层、归一化、embedding、transformer层都在这里
import torch.nn.functional as F  #函数式接口，激活函数、softmax、dropout等函数版本。

@dataclass 
class Config: #配置类，把transformer模型所有超参数统一管理，后面搭建网络时直接传config对象
    vocab_size:int=65  #词表大小，一共65个token，适合小规模任务；
    context_length:int=128 #上下文长度，模型一次最多看前面128个token;
    d_model:int=256 #模型隐层维度，也就是每个token向量的维度；注意力头、前馈网络都基于这个维度；
    n_layers:int=4 #Transformer块（block）层数，一共4层。
    n_heads:int=4 #多头注意力的头数量，这里的d_model=256，每个头维度是256/4=64。
    d_ff:int=1024 #前馈网络（Feed Forward）中间层维度，通常是d_model的几倍。
    dropout:float=0.1 #dropout概率，训练时随机置零一部分神经元，防止过拟合。
    rope_theta:float=10000.0 # RoPE9（旋转位置编码）里的\(\theta\) 基数，原版 RoPE 常用 10000，用来构造不同频率的位置旋转因子。

class RMSNorm(nn.Module): #RMS归一化
    def __init__(self,d_model,eps=1e-6):  #d_model是指模型隐层维度（特征维度），eps是指极小值，防止除零；
        super().__init__()   #调用父类nn.Module的构造，是固定写法；
        self.weight=nn.Parameter(torch.ones(d_model))  #创建可学习参数weight，初始值全1，形状[d_model]。RMSNorm用这个参数做缩放；
        self.eps=eps #把eps保存为成员变量，前向计算时使用；

    def forward(self,x):  #前向传播函数，输入x，一般形状：[batch,seq_len,d_model]
        rms=torch.rsqrt(x.pow(2).mean(dim=-1,keepdim=True)+self.eps) #得到的rms是均方根倒数
        return x*rms*self.weight #把输入按RMS缩放（RMS归一化），再乘self.weight，逐通道可学习缩放，返回归一化后的张量。

class FFN(nn.Module):#定义前馈网络，继承nn.Module，transformer里面每个注意力之后都有这个模块；
    def __init__(self,cfg):  # 构造函数，接收配置对象cfg，从里面读取超惨；
        super().__init__()   # 父类输出化；
        self.fc1 = nn.Linear(cfg.d_model,cfg.d_ff) # 第一个全连接层：维度从d_model升维到d_ff（膨胀维度，通常比d_model大）；
        self.fc2 = nn.Linear(cfg.d_ff,cfg.d_model) # 第二个全连接层：从d_ff降维回到d_model；
        self.act = nn.GELU()  # 激活函数GELU,现在Transformer很常用，比ReLU平滑；
        self.drop = nn.Dropout(cfg.dropout) # Dropout层，概率由配置cfg.dropout指定，训练时随机置零一部分值做正则。

    def forward(self,x):  #前向函数，输入x，常见形成[batch，seq_len,d_model]
        return self.drop(self.fc2(self.act(self.fc1(x))))  # 把输入x先经过第一层全连接升维、GELU激活、第二层全连接降维，最后经过dropout正则化，把结果返回。

def precompute_rope_freqs(d_k,max_seq_len,theta=10000.0):  #定义函数，实现RoPE旋转位置编码
    # 计算每个维度对的频率
    freqs=1.0/(theta**(torch.arange(0,d_k,2).float()/d_k))  
    t=torch.arange(max_seq_len).float()
    freqs=torch.outer(t,freqs)  #(max_seq_len,d_k/2)，用外积计算每个位置和每个频率的乘积；
    return freqs.cos(),freqs.sin()  # 每个都是（max_seq_len,d_k/2)，这个是后面旋转要用的cos和sin表；

def apply_rope(x,cos,sin): #对输入x做旋转；
    # x:(B,H,T,d_k)，从左到右：batch、注意力头数、序列长度、每个头的维度
    # cos/sin:(T,d_k/2)
    d_k=x.size(-1)  #取输入最后一维的大小；
    x1=x[...,:d_k // 2] 
    x2=x[...,d_k //2:] #"..."表示前面所有维度都保留，把最后一维拆成前后两半；
    out1=x1*cos-x2*sin
    out2=x2*cos+x1*sin #二维旋转公式
    return torch.cat([out1,out2],dim=-1) #把旋转后的两半沿最后一维拼回去；

class CausalSelfAttention(nn.Module):  #定义自注意力模块，继承nn.Module
    def __init__(self,cfg):  #构造函数，接收配置对象cfg，从里面读取超参数；
        super().__init__()   #父类初始化
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads" #检查d_model能否被n_heads整除；

        self.n_heads=cfg.n_heads  #保存注意力头数
        self.d_k=cfg.d_model//cfg.n_heads #每个头的维度

        self.qkv=nn.Linear(cfg.d_model,3*cfg.d_model,bias=False) #线性层，把输入映射到Q、K、V三个向量，输出维度是d_model*3
        self.proj=nn.Linear(cfg.d_model,cfg.d_model,bias=False) #线性层，把多头注意力的输出投影回d_model维度
        self.drop=nn.Dropout(cfg.dropout) #dropout层，防止过拟合

        #上三角为True，表示未来位置不可见，mask掉
        mask=torch.triu(
            torch.ones(cfg.context_length,cfg.context_length,dtype=torch.bool),diagonal=1
        )
        self.register_buffer("mask", mask, persistent=False)  #注册一个buffer，表示注意力mask，persistent=False表示不保存到模型状态字典中

        #预计算RoPE的cos和sin表
        cos,sin=precompute_rope_freqs(self.d_k,cfg.context_length,cfg.rope_theta)  #调用函数，得到cos和sin表，形状都是(context_length,d_k/2)
        self.register_buffer("cos",cos, persistent=False)  #注册buffer，保存cos表
        self.register_buffer("sin",sin, persistent=False)  #注册buffer，保存sin表

    def forward(self,x):  #前向函数，输入x，形状[batch,seq_len,d_model]
        B,T,D=x.size()  #取输入的batch、序列长度、特征维度
        # 一次性算出Q、K、V，形状[B,T,3*d_model]
        qkv=self.qkv(x)  #线性层映射到QKV，形状[B,T,3*d_model]
        q,k,v=qkv.split(D,dim=-1)  #按最后一维拆分成Q、K、V，形状都是[B,T,d_model]
        # 分头，形状[B,T,n_heads,d_k]   
        q=q.view(B,T,self.n_heads,self.d_k).transpose(1,2)  #把维度换成[B,n_heads,T,d_k]
        k=k.view(B,T,self.n_heads,self.d_k).transpose(1,2)  
        v=v.view(B,T,self.n_heads,self.d_k).transpose(1,2)

        #只对Q、K做RoPE旋转位置编码，V不需要
        q=apply_rope(q,self.cos[:T],self.sin[:T])  #调用apply_rope函数，把Q旋转位置编码
        k=apply_rope(k,self.cos[:T],self.sin[:T])  

        #计算注意力分数，形状[B,n_heads,T,T]
        scores=(q @ k.transpose(-2,-1)) * (1.0 / math.sqrt(self.d_k))  #矩阵乘法，得到注意力分数，除以sqrt(d_k)做缩放

        # 因果mask：未来位置设为 -inf
        scores=scores.masked_fill(self.mask[:T,:T],float("-inf"))  #把未来位置mask掉，填充为-inf

        # 在最后一维做softmax，得到注意力权重
        att=torch.softmax(scores,dim=-1)  #对最后一维做softmax，得到注意力权重，形状[B,n_heads,T,T]
        att=self.drop(att)  #dropout正则化

        # 用注意力权重加权v
        out =att @ v  #矩阵乘法，得到加权后的输出，形状[B,n_heads,T,d_k]

        # 合并多头，形状[B,T,d_model]
        out=out.transpose(1,2).contiguous().view(B,T,D)  #把维度换回[B,T,d_model]

        return self.proj(out)  #线性层投影回d_model维度，返回最终输出

class Block(nn.Module):  #定义Transformer块，继承nn.Module
    def __init__(self,cfg):  #构造函数，接收配置对象cfg，从里面读取超参数；
        super().__init__()   #父类初始化
        self.norm1=RMSNorm(cfg.d_model)  #第一个RMS归一化层
        self.attn=CausalSelfAttention(cfg)  #自注意力层
        self.norm2=RMSNorm(cfg.d_model)  #第二个RMS归一化层
        self.ffn=FFN(cfg)  #前馈网络层

    def forward(self,x): #定义前向传播函数
        x=x+self.attn(self.norm1(x)) #让不同token交换信息
        x=x+self.ffn(self.norm2(x)) #对每个token自己做非线性变换
        return x

class GPT(nn.Module):
    def __init__(self,cfg):  #构造函数，接收配置对象cfg，从里面读取超参数；
        super().__init__()   #父类初始化
        self.cfg=cfg  #保存配置对象
        self.token_emb=nn.Embedding(cfg.vocab_size,cfg.d_model)  #词嵌入层，把token id映射到d_model维度的向量
        self.drop=nn.Dropout(cfg.dropout)  #dropout层，防止过拟合
        self.blocks=nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])  #堆叠n_layers个Transformer块
        self.norm=RMSNorm(cfg.d_model)  #最后的RMS归一
        self.lm_head=nn.Linear(cfg.d_model,cfg.vocab_size,bias=False)  #线性层，把d_model维度映射回词表大小，输出每个token的logits
    def forward(self,idx,targets=None):  #前向函数，输入idx是token id，targets是标签
        B,T=idx.size()  #取batch和序列长度

        # token id -> 向量
        x=self.token_emb(idx)  #词嵌入层，把token id映射到d_model维度的向量，形状[B,T,d_model]
        x=self.drop(x)  #dropout正则化

        # 通过所有Transformer Block
        for block in self.blocks:
            x=block(x)  #每个block都做一次前向传播，交换信息和非线性变换
        
        # 最后的归一化
        x=self.norm(x)  #RMS归一化，形状[B,T,d_model]

        # 输出词表logits
        logits=self.lm_head(x)  #线性层，把d_model维度映射回词表大小，形状[B,T,vocab_size]

        loss=None
        if targets is not None:  #如果提供了标签，就计算交叉熵
            loss=F.cross_entropy(logits.reshape(-1,self.cfg.vocab_size),targets.reshape(-1))  #把logits和targets展平，计算交叉熵损失

        return logits,loss  #返回logits和loss    

    @torch.no_grad()  #不计算梯度，节省显存
    def generate(self,idx,max_new_tokens,temperature=1.0,top_k=None):  #生成函数，输入idx是初始token id，max_new_tokens是要生成的token数量
        for _ in range(max_new_tokens):  #循环生成max_new_tokens个token
            # 只保留最近context_length个token作为上下文
            idx_cond=idx[:,-self.cfg.context_length:]  #取最后context_length个token作为上下文
            logits,_=self(idx_cond)  #前向传播，得到logits
            logits=logits[:,-1,:]  #取最后一个位置的logits，形状[B,vocab_size]

            # 温度缩放
            logits = logits / temperature  #temperature是一个超参数，控制生成的随机性，越小越确定，越大越随机

            # 可选：只保留概率最高的top_k个token，其他token概率设为0
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))  #取top_k个最大值
                logits[logits < v[:, [-1]]] = -float('inf')  #把小于top_k的logits设为-inf

            # 转成概率并采样
            probs = F.softmax(logits, dim=-1)  #对logits做softmax，得到概率分布
            idx_next = torch.multinomial(probs, num_samples=1)  #按概率采样一个token，形状[B,1]

            # 把新token拼接到输入idx上，作为下一步的输入
            idx = torch.cat((idx, idx_next), dim=1)  #拼接新token，形状[B,T+1]

        return idx  #返回生成的token id序列