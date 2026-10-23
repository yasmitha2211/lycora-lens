import os

thermal_folder = "../TMSL21/Flir images"

filename = "1_block_1_img_20210617_131736_153.jpg"

path = os.path.join(thermal_folder, filename)

print("======================================")
print("       LOCATING FLIR DATA")
print("======================================")

with open(path, "rb") as f:
    data = f.read()

print("\nFile size:", len(data), "bytes")

# Search for FLIR-related words
search_words = [
    b"FLIR",
    b"flir",
    b"Thermal",
    b"thermal",
    b"Temperature",
    b"temperature",
    b"Radiometric",
    b"radiometric"
]

for word in search_words:

    positions = []

    start = 0

    while True:

        position = data.find(word, start)

        if position == -1:
            break

        positions.append(position)

        start = position + 1

    if positions:

        print("\nFOUND:", word.decode(errors="ignore"))

        print("Positions:", positions)

        for position in positions:

            print("\n--- Data around position", position, "---")

            start_pos = max(0, position - 200)
            end_pos = min(len(data), position + 500)

            section = data[start_pos:end_pos]

            # Try to display readable text
            text = ""

            for byte in section:

                if 32 <= byte <= 126:
                    text += chr(byte)
                else:
                    text += "."

            print(text)

print("\n======================================")
print("       SEARCH COMPLETED")
print("======================================")