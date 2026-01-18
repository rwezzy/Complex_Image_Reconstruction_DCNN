#loss_function
import torch

def complex_loss (output, target):
    loss_real=torch.mean((output.real - target.real)**2)
    loss_imag=torch.mean((output.imag - target.imag)**2)
    loss_complex = loss_real + loss_imag
    loss_mag = torch.mean((torch.abs(output) - torch.abs(target)) ** 2)
    phase_diff = torch.angle(output) - torch.angle(target)
    loss_phase=torch.mean((1-torch.cos(phase_diff)) **2)
    return 0.6*loss_complex+0.3*loss_mag+0.1*loss_phase