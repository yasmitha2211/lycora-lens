import os
from PIL import Image, ImageDraw

# Folders
thermal_folder = "../TMSL21/Flir images"
label_folder = "../TMSL21/Labels"
visible_folder = "../TMSL21/Visible-spectrum images"

# Choose one image
base_name = "1_block_1_img_20210617_131736_153"

thermal_path = os.path.join(
    thermal_folder,
    base_name + ".jpg"
)

visible_path = os.path.join(
    visible_folder,
    base_name + ".jpg"
)

label_path = os.path.join(
    label_folder,
    base_name + "_L.png"
)

# Open images
thermal = Image.open(thermal_path).convert("RGB")
visible = Image.open(visible_path).convert("RGB")
label = Image.open(label_path).convert("RGB")

print("Thermal size :", thermal.size)
print("Visible size :", visible.size)
print("Label size   :", label.size)

# Make all images same display height
display_height = 400

def resize_height(img, height):
    ratio = height / img.height
    width = int(img.width * ratio)
    return img.resize((width, height))

thermal_display = resize_height(thermal, display_height)
visible_display = resize_height(visible, display_height)
label_display = resize_height(label, display_height)

# Add titles
def add_title(img, title):
    result = Image.new(
        "RGB",
        (img.width, img.height + 40),
        "white"
    )
    result.paste(img, (0, 40))

    draw = ImageDraw.Draw(result)
    draw.text((10, 10), title, fill="black")

    return result

thermal_display = add_title(
    thermal_display,
    "THERMAL IMAGE"
)

visible_display = add_title(
    visible_display,
    "VISIBLE IMAGE"
)

label_display = add_title(
    label_display,
    "LEAF LABEL"
)

# Create combined image
total_width = (
    thermal_display.width
    + visible_display.width
    + label_display.width
)

combined = Image.new(
    "RGB",
    (total_width, display_height + 40),
    "white"
)

x = 0

combined.paste(thermal_display, (x, 0))
x += thermal_display.width

combined.paste(visible_display, (x, 0))
x += visible_display.width

combined.paste(label_display, (x, 0))

# Save result
output_folder = "../results"
os.makedirs(output_folder, exist_ok=True)

output_path = os.path.join(
    output_folder,
    "image_comparison.jpg"
)

combined.save(output_path)

print("\nComparison image created:")
print(output_path)