import torch
import torch.nn as nn
import torch.optim as optim
import gc
import cv2  # Needed for live visualization

# Absolute imports for modules inside 'src'
from src.networks.dcnn_model import OptimizedComplexCNN
from src.training.loss_function import complex_loss
# Importing display utils which are required for the live training window updates
from src.visualisation.cv2_display import cv2disp_complex, update_complex_window


def train_dcnn(
        blurred_torch,
        target_torch,
        device,
        epochs,
        display_size,
        margin,
        beam_width,
        depth_um,
        learning_rate=0.001
):
    """
    Main training function, accepting pre-processed tensors and running the DCNN loop.
    This function was derived from the training section of the original monolithic script.
    """
    # Clear memory
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # Step 5: Setup DCNN
    CNN_model = OptimizedComplexCNN().to(device)
    optimizer = optim.Adam(CNN_model.parameters(), lr=learning_rate)

    window_width = display_size * 2 + margin

    print("=" * 80)
    print(f"TRAINING DCNN - {epochs} EPOCHS")
    print(f"Depth: {depth_um} μm, Beam width: {beam_width:.3f} μm")
    print("=" * 80)

    final_loss = None

    # Training loop with LIVE UPDATES
    for epoch in range(epochs):
        output = CNN_model(blurred_torch)
        loss = complex_loss(output, target_torch)
        final_loss = loss  # Keep track of the last loss value

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Live updates every 10 epochs (copied from original main loop)
        if epoch % 10 == 0:
            with torch.no_grad():
                output_np = output.squeeze().cpu().numpy()

            if epoch == 0:
                cv2disp_complex('3. DCNN Output', output_np, 0, display_size + margin, (display_size, display_size))
            else:
                amp_resized = update_complex_window('3. DCNN Output', output_np, (display_size, display_size))

                # Add progress overlay
                amp_with_text = amp_resized.copy()
                cv2.putText(amp_with_text, f'Epoch {epoch}, Loss: {loss.item():.6f}',
                            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1, 1, cv2.LINE_AA)
                cv2.putText(amp_with_text, f'Depth: {depth_um}um, w(z)={beam_width:.2f}um',
                            (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1, 1, cv2.LINE_AA)
                cv2.imshow('4. Progress', amp_with_text)
                cv2.moveWindow('4. Progress', window_width, display_size + margin)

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

    # Return the trained model, final loss, and final output image
    return CNN_model, final_loss, final_output