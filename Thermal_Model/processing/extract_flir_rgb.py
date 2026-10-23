from flirimageextractor import FlirImageExtractor
import matplotlib.pyplot as plt

image_path = r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"

flir = FlirImageExtractor()
flir.process_image(image_path)

# Try the visual image directly from the extractor
rgb = flir.get_rgb_np()

if rgb is None:
    print("RGB image was not returned by flirimageextractor.")
    print("Thermal extraction is working, so we will inspect the FLIR file differently.")
else:
    print("RGB image shape:", rgb.shape)

    plt.figure(figsize=(10, 6))
    plt.imshow(rgb)
    plt.title("FLIR Embedded RGB Image")
    plt.axis("off")

    output = "../results/flir_embedded_rgb.jpg"
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.show()

    print("Saved:", output)