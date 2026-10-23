from flirimageextractor import FlirImageExtractor
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

thermal_path = r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"

embedded_files = glob.glob(
    r"..\results\*_embedded.jpg"
)

if not embedded_files:
    print("ERROR: Embedded visible image not found.")
    exit()

visible_path = embedded_files[0]

# --------------------------------------------------
# 2. Extract real thermal temperature data
# --------------------------------------------------

flir = FlirImageExtractor()
flir.process_image(thermal_path)

thermal = flir.get_thermal_np()

# --------------------------------------------------
# 3. Load embedded visible image
# --------------------------------------------------

visible = np.array(Image.open(visible_path))

# --------------------------------------------------
# 4. Print information
# --------------------------------------------------

print("Visible image:", visible.shape)
print("Thermal image:", thermal.shape)

print("Minimum temperature:", thermal.min())
print("Maximum temperature:", thermal.max())
print("Average temperature:", thermal.mean())

# --------------------------------------------------
# 5. Display both
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Visible image
axes[0].imshow(visible)
axes[0].set_title("FLIR Embedded Visible Image")
axes[0].axis("off")

# Thermal image
im = axes[1].imshow(
    thermal,
    cmap="inferno",
    interpolation="nearest"
)

axes[1].set_title("FLIR Thermal Temperature Map")
axes[1].set_xlabel("Thermal X")
axes[1].set_ylabel("Thermal Y")

plt.colorbar(
    im,
    ax=axes[1],
    label="Temperature (°C)"
)

plt.tight_layout()

output = r"..\results\visible_vs_thermal.jpg"

plt.savefig(
    output,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nSaved:", output)