from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from flirimageextractor import FlirImageExtractor
import glob
import os

# ============================================================
# 1. FILE PATHS
# ============================================================

thermal_path = r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"

visible_files = glob.glob(r"..\results\*_embedded.jpg")

if not visible_files:
    print("ERROR: Embedded visible image not found.")
    print("Make sure the embedded JPEG was extracted first.")
    exit()

visible_path = visible_files[0]

print("Thermal file:", thermal_path)
print("Visible file:", visible_path)


# ============================================================
# 2. LOAD EMBEDDED VISIBLE IMAGE
# ============================================================

visible_image = Image.open(visible_path).convert("RGB")
visible = np.array(visible_image)

print("Visible image size:", visible.shape)


# ============================================================
# 3. DETECT GREEN LEAF REGION
# ============================================================

R = visible[:, :, 0].astype(float)
G = visible[:, :, 1].astype(float)
B = visible[:, :, 2].astype(float)

# Green-pixel detection
green_mask = (
    (G > R * 1.05) &
    (G > B * 1.05) &
    (G > 40)
)

print("Green pixels detected:", np.sum(green_mask))


# ============================================================
# 4. EXTRACT REAL THERMAL TEMPERATURE DATA
# ============================================================

print("\nReading FLIR thermal data...")

flir = FlirImageExtractor()
flir.process_image(thermal_path)

thermal = flir.get_thermal_np()

print("Thermal array size:", thermal.shape)

print("Overall minimum temperature:",
      round(float(thermal.min()), 2), "°C")

print("Overall maximum temperature:",
      round(float(thermal.max()), 2), "°C")

print("Overall average temperature:",
      round(float(thermal.mean()), 2), "°C")


# ============================================================
# 5. CONVERT VISIBLE LEAF MASK TO THERMAL SIZE
# ============================================================

mask_image = Image.fromarray(
    (green_mask * 255).astype(np.uint8)
)

mask_image = mask_image.resize(
    (thermal.shape[1], thermal.shape[0]),
    Image.Resampling.NEAREST
)

thermal_leaf_mask = np.array(mask_image) > 127


# ============================================================
# 6. GET TEMPERATURES ONLY FROM LEAF REGION
# ============================================================

leaf_temperatures = thermal[thermal_leaf_mask]

if len(leaf_temperatures) == 0:

    print("\nERROR: No leaf pixels detected.")
    exit()


print("\n========== LEAF TEMPERATURE ==========")

print(
    "Leaf pixels:",
    len(leaf_temperatures)
)

print(
    "Leaf minimum temperature:",
    round(float(leaf_temperatures.min()), 2),
    "°C"
)

print(
    "Leaf maximum temperature:",
    round(float(leaf_temperatures.max()), 2),
    "°C"
)

print(
    "Leaf average temperature:",
    round(float(leaf_temperatures.mean()), 2),
    "°C"
)

print(
    "Leaf median temperature:",
    round(float(np.median(leaf_temperatures)), 2),
    "°C"
)


# ============================================================
# 7. CREATE THERMAL IMAGE
# ============================================================

plt.figure(figsize=(10, 7))

image = plt.imshow(
    thermal,
    cmap="inferno",
    interpolation="nearest"
)

# Draw detected leaf boundary
plt.contour(
    thermal_leaf_mask,
    levels=[0.5],
    linewidths=2
)

plt.title(
    "Thermal Image with Detected Leaf Region"
)

plt.xlabel("Thermal X")
plt.ylabel("Thermal Y")

# Use the image object for colorbar
plt.colorbar(
    image,
    label="Temperature (°C)"
)

plt.tight_layout()


# ============================================================
# 8. SAVE RESULT
# ============================================================

output = r"..\results\thermal_leaf_detection.jpg"

plt.savefig(
    output,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n========================================")
print("PROCESSING COMPLETED")
print("========================================")
print("Saved:", output)