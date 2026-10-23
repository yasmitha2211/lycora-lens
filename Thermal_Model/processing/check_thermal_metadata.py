import os
from PIL import Image

thermal_folder = "../TMSL21/Flir images"

# Same thermal image we already inspected
filename = "1_block_1_img_20210617_131736_153.jpg"

path = os.path.join(thermal_folder, filename)

print("======================================")
print("      THERMAL METADATA CHECK")
print("======================================")

img = Image.open(path)

print("\nFilename:")
print(filename)

print("\nImage information:")
print("Format :", img.format)
print("Size   :", img.size)
print("Mode   :", img.mode)

print("\nEXIF metadata:")

exif = img.getexif()

if len(exif) == 0:
    print("No EXIF metadata found.")
else:
    for tag_id, value in exif.items():
        print(tag_id, ":", value)

print("\nImage info fields:")

if img.info:
    for key, value in img.info.items():
        print(key, ":", value)
else:
    print("No additional image information found.")

print("\n======================================")
print("       METADATA CHECK COMPLETED")
print("======================================")