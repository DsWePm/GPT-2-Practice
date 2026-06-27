import torch
from torch import nn
import torch.nn.functional as F
from embedding import Embedding
from dataload import DataLoader


class Transformer:
    def __init__(self, config):
        dataLoader = DataLoader(config)
        data = dataLoader.dataset
        eb = Embedding(config, data)