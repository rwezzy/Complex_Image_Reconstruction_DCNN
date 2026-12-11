from numpy.fft import fft2, ifft2, ifft, fft
import numpy as np

# def reconstruct_complex_image_at_depth(data_cube, depth_index):
#     """
#     Reconstruct complex image at a specific depth (0-8)
#     This is the EXPERIMENTALLY BLURRED DATA from the real system
#     """
#     N_window = 128
#     N_x, N_y = 4, 62
#     peak_index = 7
#
#     data_input = data_cube[:, :, :, depth_index]
#
#     # FFT along z-axis
#     data3d_fd = ifft(data_input[:, :, :N_window], N_window, axis=2)
#     data_3d_plane = data3d_fd[:, :, peak_index]
#
#     # 2D FFT and filtering
#     data_3d_plane_fd = fft2(data_3d_plane)
#     data_3d_plane_fd[0:8, :] = 0
#     data_3d_plane_fd[1024 - 7:1024, :] = 0
#     data_3d_plane_fd[250:300, :] = 0
#     data_3d_plane_fd[800:900, :] = 0
#
#     # Shift and inverse FFT
#     data_3d_plane_fd_shift = np.roll(data_3d_plane_fd, shift=(-N_y, -N_x), axis=(0, 1))
#     im_complex = ifft2(data_3d_plane_fd_shift)
#
#     return im_complex


def create_training_target(blurred_experimental, psf):
    """
    Create initial estimate using simple frequency domain deconvolution
    This serves as the training target for the DCNN
    """
    H, W = blurred_experimental.shape

    # Pad PSF
    psf_padded = np.zeros((H, W))
    ph, pw = psf.shape
    psf_padded[:ph, :pw] = psf
    psf_shifted = np.roll(psf_padded, shift=(-ph // 2, -pw // 2), axis=(0, 1))

    # Wiener-like deconvolution
    Y_fft = fft2(blurred_experimental)
    H_fft = fft2(psf_shifted)

    noise_power = 0.075
    H_conj = np.conj(H_fft)
    wiener_filter = H_conj / (np.abs(H_fft) ** 2 + noise_power)

    X_estimate_fft = Y_fft * wiener_filter
    estimated_sharp = ifft2(X_estimate_fft)

    return estimated_sharp


def reconstruct_complex_image_at_depth(data_input):
    """
    reconstruct complex image from the single data block
    :param data_input:
    :return:
    """
    N_window = 128
    N_x, N_y = 4, 62
    peak_index = 7
    data3d_fd = ifft(data_input[:,:,:N_window], N_window, axis=2)
    data_3d_plane = data3d_fd[:,:,peak_index]
    data_3d_plane_fd=fft2(data_3d_plane)
    data_3d_plane_fd[0:8,:]=0
    data_3d_plane_fd[1024-7:1024, :]=0
    data_3d_plane_fd[250:300,:]=0
    data_3d_plane_fd[800:900,:]=0

    data_3d_plane_fd_shift = np.roll(data_3d_plane_fd, shift=(-N_y, -N_x), axis=(0,1))
    im_complex=ifft2(data_3d_plane_fd_shift)
    return im_complex


