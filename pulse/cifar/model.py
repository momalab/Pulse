import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class SevenLayerCNN(nn.Module):

    def __init__(self, in_channels: int=3, width: int=64, dropout: float=0.2):
        super().__init__()
        self.features = nn.Sequential(ConvBNReLU(in_channels, width), ConvBNReLU(width, width), nn.MaxPool2d(2), ConvBNReLU(width, width * 2), ConvBNReLU(width * 2, width * 2), nn.MaxPool2d(2), ConvBNReLU(width * 2, width * 4), ConvBNReLU(width * 4, width * 4), nn.MaxPool2d(2))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(width * 4, 1)

    def forward(self, x: torch.Tensor, return_feat: bool=False):
        feat_map = self.features(x)
        feat = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        feat = self.dropout(feat)
        logit = self.head(feat).squeeze(1)
        if return_feat:
            return (logit, feat)
        return logit
