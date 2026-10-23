from flirimageextractor import FlirImageExtractor
import matplotlib.pyplot as plt

image_path = r"..\TMSL21\Flir images\1_block_1_img_20210617_131736_153.jpg"

flir = FlirImageExtractor()
flir.process_image(image_path)

thermal = flir.get_thermal_np()

print("Thermal shape:", thermal.shape)
print("Minimum temperature:", thermal.min())
print("Maximum temperature:", thermal.max())
print("Average temperature:", thermal.mean())

plt.figure(figsize=(10, 6))

plt.imshow(thermal, cmap="inferno")
plt.colorbar(label="Temperature (°C)")
plt.title("TMSL21 Thermal Temperature Map")

plt.tight_layout()

output = "../results/thermal_temperature_map.jpg"
plt.savefig(output, dpi=200)
plt.show()

print("\nSaved:", output)