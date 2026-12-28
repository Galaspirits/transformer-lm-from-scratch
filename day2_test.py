import torch

from model import(
    Config,
    RMSNorm,
    FFN,
    precompute_rope_freqs,
    apply_rope,
    CausalSelfAttention,
    Block,
    GPT,
)

def main():
    torch.manual_seed(0)
    cfg =Config()

    # 1.RMSNorm/ FFN形状测试
    x=torch.randn(2,8,cfg.d_model)  #随机生成一个输入张量，形状[batch,seq_len,d_model]
    assert RMSNorm(cfg.d_model)(x).shape == (2,8,cfg.d_model)  #测试RMSNorm输出形状
    assert FFN(cfg)(x).shape == (2,8,cfg.d_model)  #测试FFN输出形状
    print("[PASS] RMSNorm / FFN shape")

    # 2.RoPE形状和范数测试
    q=torch.randn(2,cfg.n_heads,8,cfg.d_model // cfg.n_heads)  #随机生成一个Q张量，形状[batch,n_heads,seq_len,d_k]
    cos,sin=precompute_rope_freqs(cfg.d_model // cfg.n_heads,8,cfg.rope_theta)  #预计算RoPE的cos和sin表
    q_rot=apply_rope(q,cos,sin)  #应用RoPE
    assert q_rot.shape == q.shape
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-4)  #测试RoPE旋转后范数是否保持不变
    print("[PASS] RoPE shape / norm")

    # 3.Attention形状测试
    attn=CausalSelfAttention(cfg)  #创建一个自注意力层
    attn.eval()  #设置为评估模式，关闭dropout
    y=attn(x)  #前向传播
    assert y.shape == x.shape  #测试输出形状
    print("[PASS] Attention shape")

    # 4. Attention 因果mask测试
    x2 = x.clone()  #克隆输入张量
    x2[:,-1,:]= torch.randn(2,cfg.d_model)  #修改最后一个token的输入
    with torch.no_grad():
        y1=attn(x)  #前向传播原始输入
        y2=attn(x2)  #前向传播修改后的输入
    assert torch.allclose(y1[:,:-1,:],y2[:,:-1,:],atol=1e-5)  #测试前面token的输出是否相同
    print("[PASS] Attention causal mask")

    # 5. Block 形状测试
    block = Block(cfg)
    block.eval()
    assert block(x).shape == x.shape
    print("[PASS] Block shape")

    # 6. GPT forward 测试
    model = GPT(cfg)
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    logits, loss = model(idx)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert loss is None
    print("[PASS] GPT forward")

    # 7. GPT loss 分支测试
    _, loss = model(idx, idx)
    assert loss is not None
    assert loss.dim() == 0
    print("[PASS] GPT loss")

    # 8. GPT 整体因果性测试
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits1, _ = model(idx)
        logits2, _ = model(idx2)
    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-5)
    print("[PASS] GPT causal mask")

    # 9. generate 测试
    start = idx[:, :1]
    out = model.generate(start, max_new_tokens=5)
    assert out.shape == (2, 6)
    assert out.min() >= 0 and out.max() < cfg.vocab_size

    out2 = model.generate(
        start, max_new_tokens=5, temperature=0.8, top_k=10
    )
    assert out2.shape == (2, 6)
    print("[PASS] generate")

    # 10. 参数量
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] parameters: {n_params:,}")

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()