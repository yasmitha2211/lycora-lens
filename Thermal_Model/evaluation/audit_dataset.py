"""Read-only audit for the existing thermal pseudo-labelled JPEG dataset."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, UnidentifiedImageError
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "Thermal_Model" / "results" / "thermal_dataset.csv"
IMAGE_DIR = ROOT / "Thermal_Model" / "TMSL21" / "Flir images"
OUTPUT_DIR = ROOT / "Thermal_Model" / "evaluation"
CLASSES = ["LOW", "MEDIUM", "HIGH"]


def difference_hash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flat:
        value = (value << 1) | int(bit)
    return value


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def main() -> None:
    data = pd.read_csv(CSV_PATH)
    data["severity"] = data["severity"].astype(str).str.upper()
    missing = [name for name in data.filename if not (IMAGE_DIR / name).is_file()]
    corrupt: list[dict] = []
    exact: dict[str, list[str]] = defaultdict(list)
    hashes: list[tuple[str, int]] = []
    formats: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    for filename in data.filename:
        path = IMAGE_DIR / filename
        if not path.is_file():
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            exact[digest].append(filename)
            with Image.open(path) as image:
                formats[str(image.format)] += 1
                sizes[f"{image.width}x{image.height}"] += 1
                modes[str(image.mode)] += 1
                image.verify()
            with Image.open(path) as image:
                hashes.append((filename, difference_hash(image)))
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            corrupt.append({"filename": filename, "error": type(exc).__name__})

    exact_duplicates = [names for names in exact.values() if len(names) > 1]
    near_pairs = []
    # dHash distance is a screening signal only, not proof of a duplicate.
    for index, (left_name, left_hash) in enumerate(hashes):
        for right_name, right_hash in hashes[index + 1 :]:
            distance = hamming(left_hash, right_hash)
            if distance <= 2:
                near_pairs.append({"left": left_name, "right": right_name, "distance": distance})

    group_pattern = re.compile(r"^(?P<group>\d+_block_\d+)_img_", re.IGNORECASE)
    data["group"] = data.filename.map(
        lambda value: (group_pattern.match(str(value)).group("group")
                       if group_pattern.match(str(value)) else str(value))
    )
    train, validation = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["severity"], shuffle=True
    )
    train_names = set(train.filename)
    val_names = set(validation.filename)
    overlapping_groups = sorted(set(train.group) & set(validation.group))
    duplicate_groups_crossing_split = [
        names for names in exact_duplicates
        if any(name in train_names for name in names) and any(name in val_names for name in names)
    ]
    train_thresholds = np.percentile(train.thermal_score, [33.33, 66.67])
    val = validation.copy()
    val["train_only_label"] = pd.cut(
        val.thermal_score,
        bins=[-np.inf, train_thresholds[0], train_thresholds[1], np.inf],
        labels=CLASSES,
        include_lowest=True,
    ).astype(str)
    pseudo_label_changes = int((val.severity != val.train_only_label).sum())
    thresholds_full = np.percentile(data.thermal_score, [33.33, 66.67])
    class_distribution = {str(k): int(v) for k, v in data.severity.value_counts().reindex(CLASSES, fill_value=0).items()}
    report = {
        "dataset_csv": str(CSV_PATH.relative_to(ROOT)),
        "image_directory": str(IMAGE_DIR.relative_to(ROOT)),
        "csv_rows": int(len(data)),
        "unique_filenames": int(data.filename.nunique()),
        "missing_image_files": missing,
        "decoded_images": len(hashes),
        "corrupt_images": corrupt,
        "formats": dict(formats),
        "dimensions": dict(sizes),
        "image_modes": dict(modes),
        "class_distribution": class_distribution,
        "duplicate_file_hash_groups": exact_duplicates,
        "duplicate_groups_crossing_split": duplicate_groups_crossing_split,
        "near_duplicate_candidates_dhash_le_2": near_pairs,
        "split": {"method": "stratified random file split", "seed": 42,
                  "train_rows": len(train), "validation_rows": len(validation),
                  "filename_overlap": len(train_names & val_names),
                  "groups_in_both_splits": overlapping_groups,
                  "group_pattern_count": int(data.group.nunique())},
        "label_thresholds_celsius": {"low_medium": float(thresholds_full[0]), "medium_high": float(thresholds_full[1])},
        "train_only_thresholds_celsius": {"low_medium": float(train_thresholds[0]), "medium_high": float(train_thresholds[1])},
        "validation_labels_changed_using_train_thresholds": pseudo_label_changes,
        "thermal_score_by_class": data.groupby("severity").thermal_score.describe().round(5).to_dict(),
        "leaf_pixels_min_max": [int(data.leaf_pixels.min()), int(data.leaf_pixels.max())],
        "csv_nulls": {str(k): int(v) for k, v in data.isna().sum().items()},
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "dataset_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # Deterministic, class-stratified example montage for visual dataset review.
    tile_w, tile_h, label_h, columns = 240, 180, 44, 3
    montage = Image.new("RGB", (columns * tile_w, 3 * (tile_h + label_h)), "#f8f7f1")
    draw = ImageDraw.Draw(montage)
    for class_index, class_name in enumerate(CLASSES):
        examples = data.loc[data.severity == class_name].sort_values("filename").head(columns)
        for column, row in enumerate(examples.itertuples()):
            with Image.open(IMAGE_DIR / row.filename) as source:
                thumb = source.convert("RGB")
                thumb.thumbnail((tile_w - 8, tile_h - 8))
            x, y = column * tile_w, class_index * (tile_h + label_h)
            montage.paste(thumb, (x + (tile_w - thumb.width) // 2, y + (tile_h - thumb.height) // 2))
            draw.text((x + 5, y + tile_h + 4), f"{class_name}: {row.filename[:28]}", fill="#203329")
    montage.save(OUTPUT_DIR / "sample_visualization.png")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    distribution = [data.loc[data.severity == class_name, "thermal_score"].astype(float).to_numpy() for class_name in CLASSES]
    boxes = ax.boxplot(distribution, tick_labels=CLASSES, patch_artist=True, showfliers=True)
    for box, color in zip(boxes["boxes"], ("#4c8a61", "#d9a441", "#b75d3b")):
        box.set_facecolor(color)
        box.set_alpha(0.7)
    ax.set_title("Stored thermal-score distribution by generated class")
    ax.set_ylabel("Stored thermal_score (°C)")
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.015, "Stored values only; FLIR extraction was not independently verified.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUTPUT_DIR / "temperature_score_distribution.png", dpi=160)
    plt.close(fig)
    lines = [
        "# Thermal dataset read-only audit",
        "",
        f"- CSV rows / distinct filenames: {report['csv_rows']} / {report['unique_filenames']}",
        f"- Decoded images: {report['decoded_images']}; missing: {len(missing)}; corrupt: {len(corrupt)}",
        f"- Encoded formats: {dict(formats)}; dimensions: {dict(sizes)}",
        f"- Decoded image modes: {dict(modes)}",
        f"- Classes: {class_distribution}",
        f"- Exact duplicate groups: {len(exact_duplicates)}; near-duplicate dHash candidates (distance <= 2): {len(near_pairs)}",
        f"- Exact duplicate groups crossing train/validation: {len(duplicate_groups_crossing_split)}",
        f"- Seed-42 stratified split: {len(train)} train / {len(validation)} validation; filename overlap: {len(train_names & val_names)}",
        f"- Capture groups shared by both splits: {len(overlapping_groups)} of {data.group.nunique()} groups",
        f"- Full-data thresholds: {thresholds_full[0]:.5f}°C / {thresholds_full[1]:.5f}°C",
        f"- Train-only thresholds: {train_thresholds[0]:.5f}°C / {train_thresholds[1]:.5f}°C",
        f"- Validation labels changed when rederived using training-only thresholds: {pseudo_label_changes}/{len(validation)}",
        f"- Leaf-pixel count range: {report['leaf_pixels_min_max']}",
        "- Deterministic three-per-class visual sample montage: `sample_visualization.png`",
        "- Stored thermal-score box plot by generated class: `temperature_score_distribution.png`",
        "",
        "dHash candidates require visual review; a small distance alone does not establish duplicate samples.",
    ]
    (OUTPUT_DIR / "dataset_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
