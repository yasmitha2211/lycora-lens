import os
from PIL import Image
from PIL.ExifTags import TAGS

thermal_folder = "../TMSL21/Flir images"

filename = "1_block_1_img_20210617_131736_153.jpg"

path = os.path.join(thermal_folder, filename)

print("======================================")
print("     DEEP THERMAL METADATA CHECK")
print("======================================")

img = Image.open(path)

print("\nFile:")
print(filename)

print("\nImage:")
print("Format :", img.format)
print("Size   :", img.size)
print("Mode   :", img.mode)

# ------------------------------------------------
# EXIF
# ------------------------------------------------

exif = img.getexif()

print("\nEXIF information:")

if not exif:
    print("No EXIF information found.")
else:

    for tag_id, value in exif.items():

        tag_name = TAGS.get(tag_id, str(tag_id))

        print("\nTag :", tag_name)

        # Avoid printing huge binary data
        if isinstance(value, bytes):

            print(
                "Value: binary data",
                "(",
                len(value),
                "bytes )"
            )

        else:

            value_string = str(value)

            if len(value_string) > 300:
                value_string = value_string[:300] + "..."

            print("Value:", value_string)

# ------------------------------------------------
# IMAGE INFO
# ------------------------------------------------

print("\n======================================")
print("IMAGE INFORMATION")
print("======================================")

for key, value in img.info.items():

    print("\nKey :", key)

    if isinstance(value, bytes):

        print(
            "Value: binary data",
            "(",
            len(value),
            "bytes )"
        )

    else:

        value_string = str(value)

        if len(value_string) > 300:
            value_string = value_string[:300] + "..."

        print("Value:", value_string)

# ------------------------------------------------
# SEARCH JPEG FILE FOR FLIR WORDS
# ------------------------------------------------

print("\n======================================")
print("SEARCHING FOR FLIR INFORMATION")
print("======================================")

with open(path, "rb") as f:
    data = f.read()

search_words = [
    b"FLIR",
    b"flir",
    b"Thermal",
    b"thermal",
    b"Temperature",
    b"temperature",
    b"Radiometric",
    b"radiometric"
]

found = False

for word in search_words:

    if word in data:

        print("FOUND:", word.decode(errors="ignore"))
        found = True

if not found:

    print("No obvious FLIR temperature information found.")

print("\n======================================")
print("       CHECK COMPLETED")
print("======================================")