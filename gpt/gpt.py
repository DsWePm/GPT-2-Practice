import torch
from torch import nn
from embedding import Embedding
from block import Block


class GPT(nn.Module):
    # size_vocab 由外部 tokenizer 决定后传入，向下透传给 Embedding（单一数据源）
    def __init__(self, size_vocab, d_model, max_seq_len, dropout, n_heads, n_layers):
        super().__init__()
        self.embedding = Embedding(size_vocab=size_vocab, d_model=d_model, max_seq_len=max_seq_len, dropout=dropout)
        self.transformerBlocks = nn.ModuleList([
            Block(d_model=d_model,dropout=dropout,n_heads=n_heads,max_seq_len=max_seq_len) for _ in range(n_layers)])
        self.finalNorm = nn.LayerNorm(d_model)
        # 权重绑定(weight tying)：lm_head 直接复用 token 查找表，出口和入口共用同一张表
        self.lm_head = self.embedding.tokenMatrix


    def forward(self, token_ids):
        x = self.embedding(token_ids)
        for block in self.transformerBlocks:
            x = block(x)

        x = self.finalNorm(x)
        logits = x@self.lm_head.transpose(0,1)
        return logits

    @torch.no_grad()
    def generate(self, start_ids, max_new_tokens, max_seq_len,
                 temperature=1.0, do_sample=True):
        input_ids = start_ids
        self.eval()
        for _ in range(max_new_tokens):
            # 截断
            input_prompt = input_ids[:, -max_seq_len:]
            logits = self(input_prompt)
            logits = logits[:, -1, :] # (1, t, vocab)
            logits = logits / temperature
            probs = torch.softmax(logits, 1) # (1, vocab)
            if do_sample:
                output_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            else:
                output_token = torch.argmax(probs, dim=-1, keepdim=True)  # (1, 1)

            input_ids = torch.cat([input_ids, output_token], dim=1) # (1, t+1)

        return input_ids



