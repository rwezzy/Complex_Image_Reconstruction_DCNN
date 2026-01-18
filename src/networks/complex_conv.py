#complex_conv.py
import torch
import torch.nn as nn

class FastComplexConv2d(nn.Module):
    def __init__ (self, in_channels, out_channels, kernel_size, padding = 0):
        super(FastComplexConv2d, self).__init__()
        self.conv = nn.Conv2d(
            in_channels * 2,
            out_channels *2,
            kernel_size,
            padding = padding,
            groups=1,
            bias=True
        )

    def forward(self, x):
        x_stacked = torch.cat([x.real, x.imag], dim=1)
        out_stacked = self.conv(x_stacked)
        out_real, out_imag = torch.chunk(out_stacked, 2, dim =1)
        return torch.complex(out_real, out_imag)

