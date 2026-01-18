import numpy as np
import torch
import cv2
import gc

from src.data.load_depth_data import load_depth_data
from src.data.reconstruct_image import reconstruct_complex_image_at_depth, create_training_target
from src.psf.calc_psf import calculate_depth_dependent_psf
from src.training.loss_function import complex_loss
from src.visualisation.cv2_display import cv2disp_complex, update_complex_window
from src.networks.dcnn_model import OptimizedComplexCNN

# from scipy.io import loadmat
# import matplotlib.pyplot as plt
# import numpy as np
#
# path = r"C:\Users\danny\OneDrive\Documents\Research with Dr. Liu\.mat\matlab_depth1021.mat"
# data = loadmat(path)
#
# fig, axes = plt.subplots(3,3,figsize=(15,15))
# fig.suptitle("Comparison of experimental depth data from im1 to im9", fontsize=18)
# for level in range(1,10):
#     key = f'im_data{level}'
#     row = (level-1) //3
#     col = (level-1) %3
#
#     if key in data:
#         islice = data[key][:,:,64]
#
#         magnitude = np.abs(islice)
#         axes[row, col].imshow(magnitude, cmap='magma')
#         axes[row, col].set_title(f"Dataset: {key}")
#         axes[row, col].axis('off')
#     else:
#         axes[row, col].text(0.5, 0.5, f"{key} not found", ha='center')
#
# plt.tight_layout()
# plt.subplots_adjust(top=0.92)
# plt.show()



MAT_PATH = r"C:\Users\danny\OneDrive\Documents\Research with Dr. Liu\.mat\matlab_depth1021.mat"
WAVELENGTH_UM =0.455 #because blue light (~450nm) has a short wavelength compared to
                    # red or green so it can resolve smaller details. imaging standard.
W0_UM = 1.0 #the narrowest point of the focused beam

TARGET_SIZE = 512 #size friendly for my gpu (RTX 4060).
                # makes the math 4x faster ((512*512) = 1/4(1024*1024)).
                #FFT algorithms work fastest on powers of 2
EPOCHS = 2000
DISPLAY_SIZE = 400

if __name__ == "__main__":
    print("~" * 100) #my custom ========= barrier
    print("PROJECT 3: DCNN DECONVOLUTION WITH EXPERIMENTAL DATA")
    print("*" * 100)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✓ Device: {device}\n")

    """
    #This was to load every single layer (but it is GPU heavy and reqs selecting the depth)
    print("=" * 80)
    print("LOADING EXPERIMENTAL DATA")
    print("=" * 80)
    data_cube = load_depth_data(MAT_PATH)

    #here i added a line to choose which depth to procwess.
    DEPTH_INDEX = 4  # Index 4 = 25 micrometers
    depth_um = (DEPTH_INDEX + 1) * 5

    print(f"\n{'=' * 80}")
    print(f"PROCESSING DEPTH: {depth_um} μm (dataset index {DEPTH_INDEX})")
    print(f"{'=' * 80}")

    # Step 1: Reconstruct experimental complex image
    print("Step 1: Reconstructing experimental complex image...")
    experimental_blurred_full = reconstruct_complex_image_at_depth(data_cube, DEPTH_INDEX)
    print(f"  ✓ Original size: {experimental_blurred_full.shape}")
    """

    #THIS VERSION is to load only a specific depth (for testing purposes)
    LAYER_TO_USE = 9 #choose which layer you would like to use (1-9)
    depth_um = LAYER_TO_USE*5
    print("="*100)
    print("Loading experimental data (single layer")
    print("*"*100)
    raw_layer_data = load_depth_data(MAT_PATH, LAYER_TO_USE)

    print(f"\n{'~'*100}")

    print("Step 1: Reconstructing the experimental data complex image...")

    experimental_blurred_full = reconstruct_complex_image_at_depth(raw_layer_data)
    print(f" Original size: {experimental_blurred_full.shape}")


    #sownsamping
    print(f"Step 2: Downsampling to {TARGET_SIZE}x{TARGET_SIZE}...")
    exp_real = cv2.resize(np.real(experimental_blurred_full), (TARGET_SIZE, TARGET_SIZE))
    exp_imag = cv2.resize(np.imag(experimental_blurred_full), (TARGET_SIZE, TARGET_SIZE))
    experimental_blurred = exp_real + 1j * exp_imag

    # calculating the depth dependent psf
    print(f"Step 3: Calculating depth-dependent PSF...")
    psf, beam_width = calculate_depth_dependent_psf(
        size=TARGET_SIZE,
        z_depth_um=depth_um,
        wavelength_um=WAVELENGTH_UM,
        w0_um=W0_UM
    )
    print(f"  ✓ Beam width w(z) = {beam_width:.3f} μm")

    # Step 4: Create training target
    print(f"Step 4: Creating initial sharp estimate...")
    target_sharp = create_training_target(experimental_blurred, psf)
    print(f"  ✓ Target created")

    # setting up the dcnn
    print(f"Step 5: Initializing Deep CNN...")
    CNN_model = OptimizedComplexCNN().to(device)
    optimizer = torch.optim.Adam(CNN_model.parameters(), lr=0.001)

    # converting to tensors
    blurred_torch = torch.from_numpy(experimental_blurred).to(torch.complex64).unsqueeze(0).unsqueeze(0).to(device)
    target_torch = torch.from_numpy(target_sharp).to(torch.complex64).unsqueeze(0).unsqueeze(0).to(device)

    print(f"  ✓ Tensor shapes: {blurred_torch.shape}")
    print(f"  ✓ Ready to train!\n")

    # Display setup
    margin = 20
    window_width = DISPLAY_SIZE * 2 + margin

    cv2disp_complex('1. Experimental (Blurred)', experimental_blurred, 0, 0, (DISPLAY_SIZE, DISPLAY_SIZE))
    cv2disp_complex('2. Initial Estimate (Target)', target_sharp, window_width, 0, (DISPLAY_SIZE, DISPLAY_SIZE))

    print("=" * 80)
    print(f"TRAINING DCNN - {EPOCHS} EPOCHS")
    print(f"Depth: {depth_um} μm, Beam width: {beam_width:.3f} μm")
    print("=" * 80)

    # Training loop with LIVE UPDATES
    for epoch in range(EPOCHS):
        output = CNN_model(blurred_torch)
        loss = complex_loss(output, target_torch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Live updates every 10 epochs
        if epoch % 10 == 0:
            with torch.no_grad():
                output_np = output.squeeze().cpu().numpy()

            if epoch == 0:
                cv2disp_complex('3. DCNN Output', output_np, 0, DISPLAY_SIZE + margin, (DISPLAY_SIZE, DISPLAY_SIZE))
            else:
                amp_resized = update_complex_window('3. DCNN Output', output_np, (DISPLAY_SIZE, DISPLAY_SIZE))

                # Add progress overlay
                amp_with_text = amp_resized.copy()
                cv2.putText(amp_with_text, f'Epoch {epoch}, Loss: {loss.item():.6f}',
                            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1, 1, cv2.LINE_AA)
                cv2.putText(amp_with_text, f'Depth: {depth_um}um, w(z)={beam_width:.2f}um',
                            (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1, 1, cv2.LINE_AA)
                cv2.imshow('4. Progress', amp_with_text)
                cv2.moveWindow('4. Progress', window_width, DISPLAY_SIZE + margin)

            print(f"Epoch {epoch:4d}, Loss: {loss.item():.6f}")
            cv2.waitKey(1)

            # Memory cleanup
            if epoch % 50 == 0:
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)

    # Final results
    with torch.no_grad():
        final_output = CNN_model(blurred_torch).squeeze().cpu().numpy()

    # Calculate metrics
    mse_amp = np.mean((np.abs(final_output) - np.abs(target_sharp)) ** 2)
    mse_phase = np.mean((np.angle(final_output) - np.angle(target_sharp)) ** 2)

    # Sharpness improvement
    blurred_amp_var = np.var(np.abs(experimental_blurred))
    deconv_amp_var = np.var(np.abs(final_output))
    sharpness_ratio = deconv_amp_var / blurred_amp_var

    print(f"\nFinal Metrics:")
    print(f"  Depth: {depth_um} μm")
    print(f"  Beam width w(z): {beam_width:.3f} μm")
    print(f"  Amplitude MSE: {mse_amp:.6f}")
    print(f"  Phase MSE: {mse_phase:.6f}")
    print(f"  Sharpness improvement: {sharpness_ratio:.3f}x")

    # Display final result
    cv2disp_complex('FINAL: DCNN Deconvolved', final_output, window_width // 2, (DISPLAY_SIZE + margin) * 2,
                    (DISPLAY_SIZE, DISPLAY_SIZE))

    print("\n" + "=" * 80)
    print("SUMMARY:")
    print(f"  Method: Deep Convolutional Neural Network (DCNN)")
    print(f"  Experimental data: matlab_depth1021.mat")
    print(f"  Depth processed: {depth_um} μm")
    print(f"  PSF beam width: {beam_width:.3f} μm")
    print(f"  Final loss: {loss.item():.6f}")
    print("=" * 80)

    print("\nPress any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\n✓ Done! You can change DEPTH_INDEX to process different depths (0-8)")
    print("  Index 0 = 5μm, Index 4 = 25μm, Index 8 = 45μm")