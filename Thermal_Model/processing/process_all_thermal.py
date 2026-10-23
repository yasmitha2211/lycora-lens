import os
import csv
import numpy as np
from PIL import Image
from flirimageextractor import FlirImageExtractor

# ============================================================
# PATHS
# ============================================================

THERMAL_FOLDER = r"..\TMSL21\Flir images"
RESULT_FOLDER = r"..\results"
CSV_FILE = os.path.join(RESULT_FOLDER, "thermal_dataset.csv")

os.makedirs(RESULT_FOLDER, exist_ok=True)

# ============================================================
# FIND ALL THERMAL IMAGES
# ============================================================

files = [
    f for f in os.listdir(THERMAL_FOLDER)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

files.sort()

print("Total thermal images found:", len(files))

if len(files) == 0:
    print("ERROR: No thermal images found.")
    exit()

# ============================================================
# FIRST PASS
# Calculate temperature statistics for every image
# ============================================================

records = []

print("\nProcessing thermal images...\n")

for index, filename in enumerate(files, start=1):

    path = os.path.join(THERMAL_FOLDER, filename)

    try:

        # ----------------------------------------------------
        # FLIR thermal extraction
        # ----------------------------------------------------

        flir = FlirImageExtractor()
        flir.process_image(path)

        thermal = flir.get_thermal_np()

        # ----------------------------------------------------
        # Basic thermal statistics
        # ----------------------------------------------------

        min_temp = float(np.min(thermal))
        max_temp = float(np.max(thermal))
        mean_temp = float(np.mean(thermal))
        median_temp = float(np.median(thermal))

        # ----------------------------------------------------
        # Leaf detection using thermal image
        #
        # For this dataset we use the cooler region relative
        # to the complete thermal image as a preliminary leaf
        # region.
        # ----------------------------------------------------

        threshold = np.percentile(thermal, 60)

        leaf_mask = thermal <= threshold

        leaf_pixels = thermal[leaf_mask]

        # Safety check
        if len(leaf_pixels) == 0:
            leaf_pixels = thermal.flatten()

        leaf_min = float(np.min(leaf_pixels))
        leaf_max = float(np.max(leaf_pixels))
        leaf_mean = float(np.mean(leaf_pixels))
        leaf_median = float(np.median(leaf_pixels))

        # ----------------------------------------------------
        # Thermal score
        # ----------------------------------------------------

        thermal_score = leaf_median

        records.append({
            "filename": filename,
            "min_temperature": min_temp,
            "max_temperature": max_temp,
            "mean_temperature": mean_temp,
            "median_temperature": median_temp,
            "leaf_pixels": len(leaf_pixels),
            "leaf_min_temperature": leaf_min,
            "leaf_max_temperature": leaf_max,
            "leaf_mean_temperature": leaf_mean,
            "leaf_median_temperature": leaf_median,
            "thermal_score": thermal_score
        })

        print(
            f"[{index}/{len(files)}] "
            f"{filename} -> "
            f"Leaf Median = {leaf_median:.2f} °C"
        )

    except Exception as e:

        print(
            f"[{index}/{len(files)}] ERROR: "
            f"{filename} -> {e}"
        )


# ============================================================
# CHECK RESULTS
# ============================================================

if len(records) == 0:

    print("\nERROR: No images were successfully processed.")
    exit()

print("\n============================================")
print("THERMAL EXTRACTION COMPLETED")
print("Successful images:", len(records))
print("============================================")


# ============================================================
# CALCULATE LOW / MEDIUM / HIGH THRESHOLDS
# ============================================================

scores = np.array(
    [r["thermal_score"] for r in records]
)

low_threshold = float(np.percentile(scores, 33.33))
high_threshold = float(np.percentile(scores, 66.67))

print("\nSeverity thresholds:")
print("LOW / MEDIUM threshold :", round(low_threshold, 2), "°C")
print("MEDIUM / HIGH threshold:", round(high_threshold, 2), "°C")


# ============================================================
# ASSIGN SEVERITY
# ============================================================

for record in records:

    score = record["thermal_score"]

    if score <= low_threshold:

        severity = "LOW"

    elif score <= high_threshold:

        severity = "MEDIUM"

    else:

        severity = "HIGH"

    record["severity"] = severity


# ============================================================
# COUNT CLASSES
# ============================================================

low_count = sum(
    1 for r in records if r["severity"] == "LOW"
)

medium_count = sum(
    1 for r in records if r["severity"] == "MEDIUM"
)

high_count = sum(
    1 for r in records if r["severity"] == "HIGH"
)

print("\n============================================")
print("SEVERITY DISTRIBUTION")
print("============================================")

print("LOW    :", low_count)
print("MEDIUM :", medium_count)
print("HIGH   :", high_count)


# ============================================================
# SAVE CSV
# ============================================================

fieldnames = [
    "filename",
    "min_temperature",
    "max_temperature",
    "mean_temperature",
    "median_temperature",
    "leaf_pixels",
    "leaf_min_temperature",
    "leaf_max_temperature",
    "leaf_mean_temperature",
    "leaf_median_temperature",
    "thermal_score",
    "severity"
]

with open(
    CSV_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(records)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n============================================")
print("DATASET CREATED SUCCESSFULLY")
print("============================================")

print("CSV file:")
print(CSV_FILE)

print("\nTotal processed:", len(records))

print("\nLOW:", low_count)
print("MEDIUM:", medium_count)
print("HIGH:", high_count)

print("\nDONE.")