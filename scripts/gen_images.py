import os
from PIL import Image

RAW_IMAGE_PATH = "data/raw.jpg"
OUTPUT_DIR = "data"
RESOLUTIONS = [1024, 2048, 4096, 8192, 16384]


def main():
    if not os.path.exists(RAW_IMAGE_PATH):
        raise FileNotFoundError(
            f"Source image not found at '{RAW_IMAGE_PATH}'. "
            "Download a high-resolution image and place it there first."
        )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    img = Image.open(RAW_IMAGE_PATH).convert("L")

    for size in RESOLUTIONS:
        out_path = os.path.join(OUTPUT_DIR, f"img_{size}.pgm")
        resized = img.resize((size, size), Image.Resampling.BILINEAR)
        resized.save(out_path)
        print(f"Generated {out_path} ({size}x{size})")


if __name__ == "__main__":
    main()