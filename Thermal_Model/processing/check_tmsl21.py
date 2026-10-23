import os
from PIL import Image

# Paths
thermal_folder = "../TMSL21/Flir images"
label_folder = "../TMSL21/Labels"
visible_folder = "../TMSL21/Visible-spectrum images"

print("======================================")
print("       TMSL21 DATASET CHECK")
print("======================================")

# Get files
thermal_files = [
    f for f in os.listdir(thermal_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

label_files = [
    f for f in os.listdir(label_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

visible_files = [
    f for f in os.listdir(visible_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("\nNumber of images:")
print("Thermal images :", len(thermal_files))
print("Label images   :", len(label_files))
print("Visible images :", len(visible_files))

# Check first thermal image
if thermal_files:
    filename = thermal_files[0]
    path = os.path.join(thermal_folder, filename)

    img = Image.open(path)

    print("\n--- First Thermal Image ---")
    print("Filename :", filename)
    print("Size     :", img.size)
    print("Mode     :", img.mode)

# Check first label
if label_files:
    filename = label_files[0]
    path = os.path.join(label_folder, filename)

    img = Image.open(path)

    print("\n--- First Label Image ---")
    print("Filename :", filename)
    print("Size     :", img.size)
    print("Mode     :", img.mode)

# Check first visible image
if visible_files:
    filename = visible_files[0]
    path = os.path.join(visible_folder, filename)

    img = Image.open(path)

    print("\n--- First Visible Image ---")
    print("Filename :", filename)
    print("Size     :", img.size)
    print("Mode     :", img.mode)

print("\n======================================")
print("       CHECK COMPLETED")
print("======================================")