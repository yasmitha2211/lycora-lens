
import os
import cv2
import numpy as np

# ============================================================
# PATHS
# Run this script from Thermal_Model/processing/
# ============================================================

sample = "1_block_1_img_20210617_131736_153"

visible_path = os.path.join(
    r"..\TMSL21\Visible-spectrum images",
    sample + ".jpg"
)

label_path = os.path.join(
    r"..\TMSL21\Labels",
    sample + "_L.png"
)

embedded_path = os.path.join(
    r"..\results",
    sample + "_embedded.jpg"
)

results_folder = r"..\results"
os.makedirs(results_folder, exist_ok=True)

# ============================================================
# 1. LOAD IMAGES
# ============================================================

visible = cv2.imread(visible_path, cv2.IMREAD_COLOR)
embedded = cv2.imread(embedded_path, cv2.IMREAD_COLOR)
label = cv2.imread(label_path, cv2.IMREAD_COLOR)

for path, image in [
    (visible_path, visible),
    (embedded_path, embedded),
    (label_path, label),
]:
    if image is None:
        raise FileNotFoundError(
            f"Cannot read: {path}\n"
            "Check that the file exists."
        )

print("Original visible:", visible.shape)
print("Embedded visible:", embedded.shape)
print("Original label:", label.shape)

# ============================================================
# 2. EXTRACT THE GREEN LABEL CLASS
# OpenCV reads color channels as BGR.
# ============================================================

leaf_mask = (
    (label[:, :, 0] == 0) &
    (label[:, :, 1] == 255) &
    (label[:, :, 2] == 0)
).astype(np.uint8) * 255

background_mask = (
    (label[:, :, 0] == 165) &
    (label[:, :, 1] == 42) &
    (label[:, :, 2] == 42)
)

print("Green-class pixels:", int(np.count_nonzero(leaf_mask)))
print("Brown-class pixels:", int(np.count_nonzero(background_mask)))

if np.count_nonzero(leaf_mask) == 0:
    raise RuntimeError(
        "No green-class pixels found. Check the label colors."
    )

# Save the original binary mask.
cv2.imwrite(
    os.path.join(results_folder, sample + "_leaf_mask_original.png"),
    leaf_mask
)

# ============================================================
# 3. ALIGN THE TWO VISIBLE IMAGES
# ============================================================

gray1 = cv2.cvtColor(visible, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(embedded, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create(nfeatures=5000)

kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)

if des1 is None or des2 is None:
    raise RuntimeError("Could not find enough image features.")

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

pairs = matcher.knnMatch(des1, des2, k=2)

good = []
for pair in pairs:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.70 * n.distance:
            good.append(m)

print("Good feature matches:", len(good))

if len(good) < 10:
    raise RuntimeError("Not enough matches to align images.")

src = np.float32(
    [kp1[m.queryIdx].pt for m in good]
).reshape(-1, 1, 2)

dst = np.float32(
    [kp2[m.trainIdx].pt for m in good]
).reshape(-1, 1, 2)

H, inlier_mask = cv2.findHomography(
    src,
    dst,
    cv2.RANSAC,
    4.0
)

if H is None or inlier_mask is None:
    raise RuntimeError("Image alignment failed.")

inliers = int(inlier_mask.sum())
ratio = inliers / len(good)

print("RANSAC inliers:", inliers)
print("Inlier ratio:", round(ratio, 3))

if inliers < 20 or ratio < 0.30:
    raise RuntimeError(
        "Alignment is unreliable. No aligned mask saved."
    )

# ============================================================
# 4. TRANSFER THE BINARY MASK
# Nearest-neighbor interpolation preserves mask classes.
# ============================================================

height, width = embedded.shape[:2]

aligned_mask = cv2.warpPerspective(
    leaf_mask,
    H,
    (width, height),
    flags=cv2.INTER_NEAREST,
    borderMode=cv2.BORDER_CONSTANT,
    borderValue=0
)

mask_output = os.path.join(
    results_folder,
    sample + "_aligned_label.png"
)

cv2.imwrite(mask_output, aligned_mask)

# ============================================================
# 5. CREATE A RED OVERLAY FOR VISUAL INSPECTION
# ============================================================

overlay = embedded.copy()
leaf_pixels = aligned_mask > 0

# OpenCV uses BGR: red = (0, 0, 255)
red = np.zeros_like(overlay)
red[:, :, 2] = 255

overlay[leaf_pixels] = cv2.addWeighted(
    embedded[leaf_pixels],
    0.45,
    red[leaf_pixels],
    0.55,
    0
)

overlay_output = os.path.join(
    results_folder,
    sample + "_alignment_check.jpg"
)

cv2.imwrite(overlay_output, overlay)

# ============================================================
# 6. FINAL REPORT
# ============================================================

print("\n======================================")
print("ALIGNMENT CHECK COMPLETED")
print("======================================")
print("Original mask:", sample + "_leaf_mask_original.png")
print("Aligned mask:", mask_output)
print("Overlay:", overlay_output)
print("Aligned leaf pixels:", int(np.count_nonzero(aligned_mask)))
print("\nOpen the overlay and verify the highlighted leaf regions.")
print("Do not start training until the mask is visually verified.")