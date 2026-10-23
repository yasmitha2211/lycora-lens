import cv2
import numpy as np
import os

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

base_name = "1_block_1_img_20210617_131736_153"

thermal_path = f"../TMSL21/Flir images/{base_name}.jpg"
visible_path = f"../TMSL21/Visible-spectrum images/{base_name}.jpg"
label_path = f"../TMSL21/Labels/{base_name}_L.png"

output_folder = "../results/alignment_test"
os.makedirs(output_folder, exist_ok=True)

# --------------------------------------------------
# READ IMAGES
# --------------------------------------------------

thermal = cv2.imread(thermal_path)
visible = cv2.imread(visible_path)
label = cv2.imread(label_path)

if thermal is None:
    raise FileNotFoundError("Thermal image not found")

if visible is None:
    raise FileNotFoundError("Visible image not found")

if label is None:
    raise FileNotFoundError("Label image not found")

print("Thermal :", thermal.shape)
print("Visible :", visible.shape)
print("Label   :", label.shape)

# --------------------------------------------------
# CONVERT TO GRAYSCALE
# --------------------------------------------------

thermal_gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
visible_gray = cv2.cvtColor(visible, cv2.COLOR_BGR2GRAY)

# --------------------------------------------------
# RESIZE VISIBLE TO THERMAL SIZE
# ONLY FOR FEATURE DETECTION
# --------------------------------------------------

thermal_h, thermal_w = thermal_gray.shape

visible_resized = cv2.resize(
    visible_gray,
    (thermal_w, thermal_h)
)

# --------------------------------------------------
# ORB FEATURE DETECTION
# --------------------------------------------------

orb = cv2.ORB_create(
    nfeatures=2000
)

keypoints1, descriptors1 = orb.detectAndCompute(
    visible_resized,
    None
)

keypoints2, descriptors2 = orb.detectAndCompute(
    thermal_gray,
    None
)

print("\nVisible keypoints :", len(keypoints1))
print("Thermal keypoints :", len(keypoints2))

# --------------------------------------------------
# MATCH FEATURES
# --------------------------------------------------

if descriptors1 is None or descriptors2 is None:
    raise RuntimeError(
        "Could not find enough features."
    )

bf = cv2.BFMatcher(
    cv2.NORM_HAMMING,
    crossCheck=True
)

matches = bf.match(
    descriptors1,
    descriptors2
)

matches = sorted(
    matches,
    key=lambda x: x.distance
)

print("Total matches :", len(matches))

# Keep good matches
good_matches = matches[:50]

print("Good matches  :", len(good_matches))

# --------------------------------------------------
# DRAW MATCHES
# --------------------------------------------------

match_image = cv2.drawMatches(
    visible_resized,
    keypoints1,
    thermal_gray,
    keypoints2,
    good_matches,
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

match_path = os.path.join(
    output_folder,
    "feature_matches.jpg"
)

cv2.imwrite(
    match_path,
    match_image
)

print("\nFeature match image saved:")
print(match_path)

# --------------------------------------------------
# CALCULATE TRANSFORMATION
# --------------------------------------------------

if len(good_matches) < 10:
    print(
        "\nNot enough matches to calculate alignment."
    )
    exit()

src_points = np.float32([
    keypoints1[m.queryIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

dst_points = np.float32([
    keypoints2[m.trainIdx].pt
    for m in good_matches
]).reshape(-1, 1, 2)

H, mask = cv2.findHomography(
    src_points,
    dst_points,
    cv2.RANSAC,
    5.0
)

if H is None:
    print("\nCould not calculate transformation.")
    exit()

inliers = int(mask.sum())

print("\nTransformation calculated.")
print("Inlier matches :", inliers)

# --------------------------------------------------
# TRANSFORM LABEL TO THERMAL SIZE
# --------------------------------------------------

warped_label = cv2.warpPerspective(
    label,
    H,
    (thermal_w, thermal_h)
)

label_path_output = os.path.join(
    output_folder,
    "thermal_leaf_label.png"
)

cv2.imwrite(
    label_path_output,
    warped_label
)

print("\nMapped leaf label saved:")
print(label_path_output)

# --------------------------------------------------
# CREATE THERMAL OVERLAY
# --------------------------------------------------

# Leaf pixels are green in original label
leaf_mask = cv2.inRange(
    warped_label,
    np.array([0, 200, 0]),
    np.array([100, 255, 100])
)

# Create green overlay
overlay = thermal.copy()

green = np.zeros_like(thermal)
green[:, :, 1] = 255

overlay[leaf_mask > 0] = cv2.addWeighted(
    thermal[leaf_mask > 0],
    0.5,
    green[leaf_mask > 0],
    0.5,
    0
)

# Save overlay
overlay_path = os.path.join(
    output_folder,
    "thermal_leaf_overlay.jpg"
)

cv2.imwrite(
    overlay_path,
    overlay
)

print("\nFinal overlay saved:")
print(overlay_path)

print("\n======================================")
print("       ALIGNMENT TEST COMPLETED")
print("======================================")