import os
from PIL import Image

thermal_folder = "../TMSL21/Flir images"

files = [
    f for f in os.listdir(thermal_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print("Total thermal images:", len(files))
print("\nChecking first 10 thermal images:\n")

for i, filename in enumerate(files[:10], start=1):

    path = os.path.join(thermal_folder, filename)

    img = Image.open(path)

    print(f"{i}. {filename}")
    print("   Size :", img.size)
    print("   Mode :", img.mode)
    print("   Format:", img.format)

    # Print JPEG information keys
    if img.info:
        print("   Info keys:", list(img.info.keys()))
    else:
        print("   Info keys: None")

    print()