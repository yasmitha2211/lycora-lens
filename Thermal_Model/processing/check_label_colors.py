
import cv2
import numpy as np
import os

label_path = (
    r"..\TMSL21\Labels"
    r"\1_block_1_img_20210617_131736_153_L.png"
)

output_path = (
    r"..\results\label_color_check.jpg"
)

label = cv2.imread(label_path)

if label is None:
    raise FileNotFoundError(label_path)

# OpenCV reads colors in BGR order.
green = np.all(label == [0, 255, 0], axis=2)
brown = np.all(label == [42, 42, 165], axis=2)

print("Green pixels:", int(green.sum()))
print("Brown pixels:", int(brown.sum()))

# Create a side-by-side view of the two possible classes.
original = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)

green_view = np.zeros_like(original)
green_view[green] = [0, 255, 0]

brown_view = np.zeros_like(original)
brown_view[brown] = [165, 42, 42]

# Save separate class masks so they can be inspected.
cv2.imwrite(
    r"..\results\green_class_mask.png",
    green.astype(np.uint8) * 255
)

cv2.imwrite(
    r"..\results\brown_class_mask.png",
    brown.astype(np.uint8) * 255
)

print("Saved:")
print(r"..\results\green_class_mask.png")
print(r"..\results\brown_class_mask.png")