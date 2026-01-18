#activations.py
import torch.nn as nn
import torch

class ComplexPReLU(nn.Module):
    def __init__(self, num_parameters=1):
        super(ComplexPReLU, self).__init__()
        self.prelu_real = nn.PReLU(num_parameters)
        self.prelu_imag = nn.PReLU(num_parameters)

    def forward(self, b):
        return torch.complex(
            self.prelu_real(b.real),
            self.prelu_imag(b.imag)
        )

