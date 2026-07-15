import os
import torch
from gpt import GPT


def eval(dataloader, config, device):
    """加载训练好的 checkpoint，根据提示词生成文本。"""
    tokenizer = dataloader.tokenizer
    size_vocab = tokenizer.size_vocab

    model = GPT(
        size_vocab=size_vocab,
        d_model=config["d_model"],
        max_seq_len=config["max_seq_len"],
        dropout=config["dropout"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"]
    ).to(device)

    # 加载训练好的权重
    ckpt_path = os.path.join(config['save_dir'], 'ckpt.pt')
    if not os.path.exists(ckpt_path):
        print(f"[eval] 找不到 checkpoint：{ckpt_path}，请先训练。")
        return
    ckpt = torch.load(ckpt_path, weights_only=False)
    model.load_state_dict(ckpt['model'])
    print(f"[eval] 已加载 checkpoint（epoch {ckpt['epoch']}）")

    # 生成参数（从 config 读，没有就用默认）
    prompt = config.get('prompt', '中国')
    max_new_tokens = config.get('max_new_tokens', 200)
    temperature = config.get('temperature', 1.0)
    do_sample = config.get('do_sample', True)

    # 提示词 -> id 张量 (1, t)
    start_ids = torch.tensor([tokenizer.encode(prompt)], device=device)

    out = model.generate(
        start_ids,
        max_new_tokens=max_new_tokens,
        max_seq_len=config['max_seq_len'],
        temperature=temperature,
        do_sample=do_sample,
    )
    text = tokenizer.decode(out[0].tolist())

    print("=" * 60)
    print(f"[eval] 提示词: {prompt}")
    print(f"[eval] 温度: {temperature}  采样: {do_sample}")
    print("-" * 60)
    print(text)
    print("=" * 60)
