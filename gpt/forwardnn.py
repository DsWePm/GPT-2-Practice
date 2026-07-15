from torch import nn

class ForwardNeuralNetwork(nn.Module):
    def __init__(self, d_model:int, dropout:float):
        super().__init__()
        d_ff = d_model * 4
        self.layer1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.layer1(x)
        x = self.gelu(x)
        x = self.layer2(x)
        x = self.dropout(x)
        return x

