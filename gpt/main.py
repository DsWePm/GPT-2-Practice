import torch
from train import train
from eval import eval
from test import test
from dataloader import DataLoader
from config import Config


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("device: ",device)

    config = Config("config.json").config
    dataloader = DataLoader(config)

    if config["mode"] == 0:
        train(dataloader, config, device)
    elif config["mode"] == 1:
        eval(dataloader, config, device)
    else:
        test(dataloader, config, device)