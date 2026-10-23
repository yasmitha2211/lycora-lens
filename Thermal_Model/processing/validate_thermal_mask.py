
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from flirimageextractor import FlirImageExtractor

sample = "1_block_1_img_20210617_131736_153"

thermal_path = os.path.join(
    r"..\TMSL21\Flir images", sample + ".jpg"
)
mask_path = os.path.join(
    r"..\results", sample + "_aligned_label.png"
)
output_path = os.path.join(
    r"..\results", sample + "_thermal_mask_check.jpg"
)

if not os.path.isfile(thermal_path):
    raise FileNotFoundError(thermal_path)

if not os.path.isfile(mask_path):
    raise FileNotFoundError(mask_path)

# Extract actual calibrated thermal temperatures
flir = FlirImageExtractor()
flir.process_image(thermal_path)
thermal = flir.get_thermal_np()

# Load aligned mask
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
if mask is None:
    raise RuntimeError("Could not read aligned mask.")

print("Thermal shape:", thermal.shape)
print("Mask shape:", mask.shape)

# Resize for VISUAL INSPECTION ONLY.
# This does not establish sensor alignment.
mask_small = cv2.resize(
    mask,
    (thermal.shape[1], thermal.shape[0]),
    interpolation=cv2.INTER_NEAREST
) > 127

print("Mask pixels after resize:", int(mask_small.sum()))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(thermal, cmap="inferno")
axes[0].set_title("FLIR Thermal Image")
axes[0].set_xlabel("Thermal X")
axes[0].set_ylabel("Thermal Y")

axes[1].imshow(thermal, cmap="inferno")
axes[1].contour(
    mask_small,
    levels=[0.5],
    colors=["cyan"],
    linewidths=1
)
axes[1].set_title("Resized Mask Overlay - Inspection Only")
axes[1].set_xlabel("Thermal X")
axes[1].set_ylabel("Thermal Y")

plt.tight_layout()
plt.savefig(output_path, dpi=180)
plt.close()

print("\nSaved inspection image:")
print(output_path)
print("\nIMPORTANT: This resized overlay is not proof of")
print("thermal-to-visible alignment. Do not create final")
print("severity labels from it yet.")