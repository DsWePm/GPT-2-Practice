import torch
from torch import nn

class Embedding(nn.Module):
    # size_vocab 由外部的 tokenizer 决定后传入（单一数据源）：
    # 词表只在一个地方构建，Embedding 不再自己 new Tokenizer，避免 id 不一致。
    def __init__(self, size_vocab, d_model, max_seq_len, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout) # 训练时随机把一部分神经元输出置 0，防止过拟合

        # 两个可训练参数矩阵：token 查找表 和 位置查找表
        self.tokenMatrix = nn.Parameter(torch.randn(size_vocab, d_model) * 0.02)
        self.posMatrix = nn.Parameter(torch.randn(max_seq_len, d_model) * 0.02)


    def forward(self, x: torch.Tensor):
        tokenVector = self.tokenMatrix[x]
        pos_seq = self.posMatrix[torch.arange(x.shape[1], device=x.device)]
        return self.dropout(tokenVector + pos_seq)




