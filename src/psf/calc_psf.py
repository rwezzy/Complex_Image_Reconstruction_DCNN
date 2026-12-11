#calc_psf
import numpy as np

def calculate_depth_dependent_psf(size, z_depth_um, wavelength_um=0.455, w0_um=1.0):
    z_R = np.pi * w0_um ** 2 / wavelength_um
    w_z = w0_um * np.sqrt(1 + (z_depth_um / z_R) ** 2)
    pixel_size_um = 1.0
    y,x = np.mgrid[-size //2: size //2, -size //2: size //2]
    x = x*pixel_size_um
    y = y*pixel_size_um
    radius_sq = x**2 + y **2
    psf = np.exp(-2*radius_sq/(w_z**2))
    psf /= np.sum(psf)
    return psf, w_z
