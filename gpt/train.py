import torch
import os
import time
from torch import nn
from gpt import GPT


def format_time(seconds):
    """秒 -> 可读的 时:分:秒"""
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def train(dataloader, config, device):
    size_vocab = dataloader.tokenizer.size_vocab

    # 可选子集：config 里设了 max_train_tokens 就只用前这么多 token（快速试跑/省内存）
    max_tokens = config.get('max_train_tokens', None)
    train_x, train_y = dataloader.build_chunks('train', config['block_size'], max_tokens=max_tokens)

    model = GPT(
        size_vocab=size_vocab,
        d_model=config["d_model"],
        max_seq_len=config["max_seq_len"],
        dropout=config["dropout"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"]
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learn_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # ---- 训练前信息汇总 ----
    n_params = sum(p.numel() for p in model.parameters())
    batch_size = config['batch_size']
    steps_per_epoch = (train_x.shape[0] + batch_size - 1) // batch_size
    log_every = config.get('log_every', 50)

    print("=" * 60)
    print(f"[train] 设备: {device}")
    print(f"[train] 参数量: {n_params/1e6:.2f} M")
    print(f"[train] 词表大小: {size_vocab}")
    print(f"[train] 训练块数: {train_x.shape[0]:,}  (block_size={config['block_size']})")
    print(f"[train] batch={batch_size}  ->  {steps_per_epoch:,} 步/epoch")
    print(f"[train] 学习率: {config['learn_rate']}   epoch 数: {config['n_epoch']}")
    print("=" * 60)

    # ---- 断点续训：先建 model+optimizer，再 load ----
    start_epoch = 0
    ckpt_path = os.path.join(config['save_dir'], 'ckpt.pt')
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        print(f"[train] 续训：从 epoch {start_epoch} 开始\n")

    model.train()
    train_start = time.time()

    for epoch in range(start_epoch, config['n_epoch']):
        epoch_start = time.time()
        running_loss = 0.0
        step = 0
        for xb, yb in dataloader.iterate_batches(
                train_x, train_y, batch_size=batch_size, shuffle=True, device=device):

            output = model(xb)
            loss = criterion(output.reshape(-1, size_vocab), yb.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            step += 1

            # 每 log_every 步打印一次：进度 / 平均loss / 速度 / 本 epoch 预估剩余
            if step % log_every == 0:
                elapsed = time.time() - epoch_start
                speed = step / elapsed                       # 步/秒
                avg_loss = running_loss / step
                remaining = (steps_per_epoch - step) / speed
                print(f"  epoch {epoch} | step {step:>6}/{steps_per_epoch} "
                      f"| loss {loss.item():.4f} (avg {avg_loss:.4f}) "
                      f"| {speed:.1f} it/s | 本epoch剩余 ~{format_time(remaining)}")

        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(1, step)
        print(f"[train] epoch {epoch} 完成 | 平均loss {avg_loss:.4f} | 耗时 {format_time(epoch_time)}")

        # 每 save_every 个 epoch 存一次 checkpoint
        if epoch % config['save_every'] == 0:
            os.makedirs(config['save_dir'], exist_ok=True)
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
            }, ckpt_path)
            print(f"[train] 已保存 checkpoint -> {ckpt_path}")

    print(f"\n[train] 训练结束，总耗时 {format_time(time.time() - train_start)}")
