import torch
from torch import nn
from tokenizer import *


class Embedding(nn.Module):
    def __init__(self, config, data):
        super().__init__()
        self.tokenizer = Tokenizer(data['train'])
        self.size_vocab = len(self.tokenizer.vocabTable)

        self.tokenMatrix = nn.Parameter(torch.randn(self.size_vocab, config['d_model']) * 0.02)
        self.posMatrix = nn.Parameter(torch.randn(config['max_seq_len'], config['d_model']) * 0.02)


    def forward(self, x: torch.Tensor):
        tokenVector = self.tokenMatrix[x]
        pos_seq = self.posMatrix[torch.arange(x.shape[1], device=x.device)]
        return tokenVector + pos_seq




