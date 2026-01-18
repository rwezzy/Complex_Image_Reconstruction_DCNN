#load_depth_data
from scipy.io import loadmat
import numpy as np

def load_depth_data(mat_path, layer_num):
    print(f"Loading experimental data from: {mat_path}")
    print(f"targeting layer {layer_num}")
    mat_data = loadmat(mat_path, variable_names=[f'im_data{layer_num}'])
    data_cube = np.zeros((1024, 1024, 128, 9), dtype=complex)

    key = f'im_data{layer_num}'
    if key in mat_data:
        return mat_data[key]
    else:
        raise ValueError(f"No data found for layer {layer_num}")

""" This loads all nine layers """
# def load_depth_data(mat_path):
#     print(f"Loading experimental data from: {mat_path}")
#     mat_data = loadmat(mat_path)
#     data_cube = np.zeros((1024, 1024, 128, 9), dtype=complex)
#     for i in range(1, 10):
#         key = f'im_data{i}'
#         if key in mat_data:
#             data_cube[:, :, :, i - 1] = mat_data[key]
#             print(f"  ✓ Loaded {key}")
#     return data_cube
