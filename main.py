import numpy
import torch #torch is the ML lib devved by FB'ss AI research lab
import cv2 #computer vision 2 main library for computer vision related stuff
import torch.nn #the nueral networks module inside torch which has the stuff i need to create the deep learning model
from numpy.fft import fft2 #performs the 2D forward fft
from numpy.fft import ifft2 # 2D inverse fft
from numpy.fft import fft # for 1d forward fft
from numpy.fft import ifft #1D inverse fft
from scipy.io import loadmat #loadmat is to load data files that are saved in the matlab .mat format
import gc #garbage collector will make it faster by automatically freeing up memory taken by objects within the code that are not being used anymore


