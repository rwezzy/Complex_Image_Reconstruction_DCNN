import numpy as np
import cv2

def cv2disp_complex(name, complex_image, xpos, ypos, display_size=(400, 400)):
    amplitude = np.abs(complex_image)
    phase = np.angle(complex_image)
    amp_display = amplitude / (np.max(amplitude) + 1e-15)
    phase_display = (phase + np.pi) / (2 * np.pi)
    amp_resized = cv2.resize(amp_display.astype(np.float32), display_size, interpolation=cv2.INTER_LINEAR)
    phase_resized = cv2.resize(phase_display.astype(np.float32), display_size, interpolation=cv2.INTER_LINEAR)
    combined = np.hstack([amp_resized, phase_resized])
    cv2.imshow(name, combined)
    cv2.moveWindow(name, xpos, ypos)

def update_complex_window(name, complex_image, display_size):
    amplitude = np.abs(complex_image)
    phase = np.angle(complex_image)
    amp_display = amplitude / (np.max(amplitude) + 1e-15)
    phase_display = (phase + np.pi) / (2 * np.pi)
    amp_resized = cv2.resize(amp_display.astype(np.float32), display_size, interpolation=cv2.INTER_LINEAR)
    phase_resized = cv2.resize(phase_display.astype(np.float32), display_size, interpolation=cv2.INTER_LINEAR)
    combined = np.hstack([amp_resized, phase_resized])
    cv2.imshow(name, combined)
    return amp_resized