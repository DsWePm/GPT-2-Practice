from torch import nn
from forwardnn import ForwardNeuralNetwork
from multiHeadAttention import MultiHeadAttention


class Block(nn.Module):
    def __init__(self, d_model, dropout, n_heads, max_seq_len):
        super().__init__()
        self.FNN = ForwardNeuralNetwork(d_model=d_model, dropout=dropout)
        self.MHAttention = MultiHeadAttention(n_heads=n_heads, d_model=d_model, max_seq_len=max_seq_len)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)


    def forward(self, x):
        # 不要用+=那样是原地(in-place)操作,直接改掉 x 本身。
        # 但 x 是需要梯度的张量,反向传播需要它的原始值,原地修改会破坏计算图,
        # 轻则报错(a leaf Variable that requires grad is being used in an in-place operation),重则梯度算错。
        x = x + self.MHAttention(self.norm1(x))
        x = x + self.FNN(self.norm2(x))
        return x
