#dcnn_model.py
import torch.nn as nn
from .complex_conv import FastComplexConv2d
from .activations import ComplexPReLU


class OptimizedComplexCNN(nn.Module):
    def __init__(self):
        super(OptimizedComplexCNN, self).__init__()
        self.conv1 = FastComplexConv2d(1, 16, 5, padding = 2)
        self.act1 = ComplexPReLU(16)
        self.conv2 = FastComplexConv2d(16, 16, 5, padding = 2)
        self.act2 = ComplexPReLU(16)
        self.conv3 = FastComplexConv2d(16, 16, 5, padding =2)
        self.act3 = ComplexPReLU(16)
        self.conv_out = FastComplexConv2d(16, 1, 5, padding=2)

    def forward(self, c):
        c = self.act1(self.conv1(c))
        c = self.act2(self.conv2(c))
        c = self.act3(self.conv3(c))
        c = self.conv_out(c)
        return c



