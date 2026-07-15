import os
import torch
from tokenizer import Tokenizer


class DataLoader:
    """数据入口：构造时就把数据准备好（带缓存）。
    命中缓存 -> 直接读，跳过下载/建词表/编码；
    未命中   -> 下载+划分+建词表+编码 id 流，然后存盘。
    构造后可用：self.tokenizer、self.splits（各 split 的一维 id 流）。
    """
    def __init__(self, config):
        self.config = config
        cache_path = os.path.join(config['cache_dir'], 'preprocessed.pt')

        # ---- 缓存检查放在最前：命中就完全跳过昂贵的下载/建词表 ----
        if os.path.exists(cache_path):
            print(f"[data] 命中缓存，直接读取 {cache_path}")
            blob = torch.load(cache_path, weights_only=False)  # 自己生成的可信文件
            self.tokenizer = Tokenizer.from_vocab(blob['tokens'])
            self.splits = blob['splits']
            return

        # ---- 未命中：完整预处理一次 ----
        print("[data] 未找到缓存，开始预处理（只需一次）...")
        dataset = self._download_and_split()          # 下载 + 划分
        self.tokenizer = Tokenizer(dataset['train'])   # 第 1 趟：建词表
        eos_id = self.tokenizer.getIndex('<EOS>')

        self.splits = {}
        for name in ['train', 'validation', 'test']:
            self.splits[name] = self._encode_split(dataset[name]['content'], eos_id)
            print(f"[data] {name}: {self.splits[name].numel():,} tokens")

        self._save_cache(cache_path)

    def _download_and_split(self):
        from datasets import load_dataset, DatasetDict
        os.environ["HF_HOME"] = self.config['cache_dir']
        ds = load_dataset( self.config['name'], cache_dir=self.config['cache_dir'])

        train_temp = ds["train"].train_test_split(
            test_size=1 - self.config['train_ratio'],
            seed=self.config['seed']
        )
        val_test = train_temp["test"].train_test_split(
            test_size=self.config['test_ratio'] / (self.config['val_ratio'] + self.config['test_ratio']),
            seed=self.config['seed']
        )
        return DatasetDict({
            "train": train_temp["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        })

    def _encode_split(self, articles, eos_id):
        """一个 split 的所有文章 -> 一条 id 流：文章id + EOS + 文章id + EOS ..."""
        ids = []
        for text in articles:
            ids.extend(self.tokenizer.encode(text))   # extend：逐个追加
            ids.append(eos_id)                         # 每篇末尾加 EOS
        return torch.tensor(ids, dtype=torch.long)

    def _save_cache(self, cache_path):
        # 词表存成"按 id 顺序的 token 列表"，加载时能唯一还原
        tokens = [self.tokenizer.vocabTable[i] for i in range(len(self.tokenizer.vocabTable))]
        os.makedirs(self.config['cache_dir'], exist_ok=True)
        torch.save({'tokens': tokens, 'splits': self.splits}, cache_path)
        print(f"[data] 预处理完成，已缓存到 {cache_path}")

    def build_chunks(self, split_name, block_size, max_tokens=None):
        """把某个 split 的 id 流切成定长块。
        每块 T+1 个 token，步长 T，尾巴丢弃；input=前T，target=错位后T。
        max_tokens 不为 None 时只用前 max_tokens 个 token（子集/省内存）。
        返回 (x, y)，形状都是 (num_chunks, T)。"""
        ids = self.splits[split_name]
        if max_tokens is not None:
            ids = ids[:max_tokens]
        T = block_size
        N = ids.numel()
        # i ∈ {0, T, 2T, ...} 且 i < N-T，保证 i+T+1 <= N（尾巴自动丢弃）
        starts = range(0, N - T, T)
        x = torch.stack([ids[i : i + T] for i in starts])
        y = torch.stack([ids[i + 1 : i + T + 1] for i in starts])
        return x, y

    @staticmethod
    def iterate_batches(x, y, batch_size, shuffle=True, device='cpu'):
        """把 (x, y) 按 batch_size 分组，逐批产出。每个 epoch 调一次即可重新打乱。"""
        n = x.shape[0]
        order = torch.randperm(n) if shuffle else torch.arange(n)
        for b in range(0, n, batch_size):
            idx = order[b : b + batch_size]
            yield x[idx].to(device), y[idx].to(device)
