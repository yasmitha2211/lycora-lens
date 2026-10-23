from flirimageextractor import FlirImageExtractor

# Change this path if your TMSL21 folder is somewhere else
image_path = r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"

try:
    flir = FlirImageExtractor()

    # Process the FLIR image
    flir.process_image(image_path)

    # Get temperature information
    thermal_np = flir.get_thermal_np()

    print("SUCCESS!")
    print("Thermal array shape:", thermal_np.shape)
    print("Minimum temperature:", thermal_np.min())
    print("Maximum temperature:", thermal_np.max())
    print("Average temperature:", thermal_np.mean())

except Exception as e:
    print("ERROR:")
    print(type(e).__name__)
    print(e)