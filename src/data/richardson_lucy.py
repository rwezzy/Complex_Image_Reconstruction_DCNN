import numpy as np
from scipy.signal import convolve2d
from skimage.restoration import richardson_lucy
from skimage import io, color
from skimage.util import img_as_float

def create_training_target(blurred_experimental, psf):
