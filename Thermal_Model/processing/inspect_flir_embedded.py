
import subprocess
from pathlib import Path

# FLIR sample image
image_path = Path(
    r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"
)

# ExifTool location found previously on your computer
exiftool = Path(
    r"C:\Users\Admin\anaconda3\Lib\site-packages"
    r"\dji_executables\dji_thermal_sdk_v1.7"
    r"\exiftool-12.35.exe"
)

if not image_path.is_file():
    raise FileNotFoundError(
        f"FLIR image not found: {image_path.resolve()}"
    )

if not exiftool.is_file():
    raise FileNotFoundError(
        f"ExifTool not found: {exiftool}\n"
        "Check the executable path in your DJI Thermal SDK folder."
    )

print("ExifTool:", exiftool)
print("Image:", image_path.resolve())

# Display metadata tags, not the binary image data
print("\n----- FLIR IMAGE METADATA -----")

result = subprocess.run(
    [
        str(exiftool),
        "-a",
        "-G1",
        "-s",
        "-RawThermalImageWidth",
        "-RawThermalImageHeight",
        "-RawThermalImageType",
        "-EmbeddedImageWidth",
        "-EmbeddedImageHeight",
        "-EmbeddedImageType",
        "-ImageSource",
        "-CameraModelName",
        str(image_path.resolve()),
    ],
    capture_output=True,
    text=True,
    errors="replace",
)

print(result.stdout)

if result.returncode != 0:
    print("ExifTool error:")
    print(result.stderr)