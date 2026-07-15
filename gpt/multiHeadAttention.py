import torch
import math
from torch import nn

class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, d_model, max_seq_len):
        super().__init__()
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model
        # 统一用 nn.Linear。它内部封装了一个 weight（shape 为 (out, in)），
        # 前向时算 x @ weight.T (+ bias)。bias=False 与 GPT-2 的 attention 投影一致。
        #
        # 手写等价写法（对照理解，不要同时启用）：
        #   self.queryWeight = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        #   Q = x @ self.queryWeight
        # 区别：nn.Linear 权重是 (out, in) 算 x @ W.T；手写 Parameter 是 (in, out) 算 x @ W，
        #       方向互为转置，效果等价；nn.Linear 还自带更好的默认初始化。
        self.queryWeight = nn.Linear(d_model, d_model, bias=False)
        self.keyWeight = nn.Linear(d_model, d_model, bias=False)
        self.valueWeight = nn.Linear(d_model, d_model, bias=False)
        self.outWeight = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer(
            "causalMask",
            torch.tril(torch.ones(max_seq_len, max_seq_len))
        )



    def forward(self, x:torch.Tensor):
        # All heads QKV
        B, T, _ = x.shape
        # nn.Linear 像函数一样调用：layer(x) 内部做 x @ W.T
        Q = self.queryWeight(x)
        K = self.keyWeight(x)
        V = self.valueWeight(x)

        Q = Q.reshape(B, T, self.n_heads, self.d_k).transpose(1,2)
        K = K.reshape(B, T, self.n_heads, self.d_k).transpose(1,2)
        V = V.reshape(B, T, self.n_heads, self.d_k).transpose(1, 2)

        mask = self.causalMask[:T, :T]
        scores = (Q@K.transpose(-2, -1)/math.sqrt(self.d_k))
        scores = scores.masked_fill(mask == 0, float("-inf"))
        output = torch.softmax(scores, dim=-1)@V
        output = output.transpose(1,2).reshape(B,T,self.d_model)
        output = self.outWeight(output)
        return output