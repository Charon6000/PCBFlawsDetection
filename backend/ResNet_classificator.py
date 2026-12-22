import torch.nn as nn, config
import torch.nn.functional as F
from functools import partial

# Residual unit implementation for resnet-34
class ResidualUnit(nn.Module):
    def __init__(self, in_chanells, out_channels, stride = 1):
        super().__init__()
        DefaultConv2d = partial(nn.Conv2d, kernel_size=3, stride=1, padding=1,bias = False)
        self.main_layers = nn.Sequential(
            DefaultConv2d(in_channels=in_chanells, out_channels=out_channels, stride=stride),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            DefaultConv2d(in_channels=out_channels, out_channels=out_channels),
            nn.BatchNorm2d(out_channels),
        )
        if stride > 1:
            self.skip_connection = nn.Sequential(
                DefaultConv2d(in_channels=in_chanells, out_channels=out_channels, stride=stride, kernel_size=1, padding=0),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip_connection = nn.Identity()

    def forward(self, X):
        return F.relu(self.main_layers(X) + self.skip_connection(X))

# ResNet-34 Implementation
class ResNet34(nn.Module):
    def __init__(self, num_classes = 6):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        ]
        prev_filters = 64
        for filters in [64]*3 + [128]*4 + [256]*6 + [512]*3:
            stride  = 1 if filters == prev_filters else 2
            layers.append(ResidualUnit(prev_filters, filters, stride=stride))
            prev_filters = filters
        layers += [
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Linear(512, num_classes),
        ]
        self.resnet = nn.Sequential(*layers)

    def forward(self, X):
        return self.resnet(X)

def build_resnet_model(standarize):
    return nn.Sequential(standarize, ResNet34(num_classes=config.NUM_CLASSES))