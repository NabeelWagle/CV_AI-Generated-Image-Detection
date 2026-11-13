"""Small visual smoke test. Run from a temporary directory to contain outputs."""
from PIL import Image, ImageDraw

if __package__:
    from .image_augmentations import reduce_resolution, jpeg_compression, gaussian_blur
else:
    from image_augmentations import reduce_resolution, jpeg_compression, gaussian_blur


def main():
    # 1. Create a sample image
    image = Image.new("RGB", (512, 512), "lightblue")

    # Add some details to make transformations visible
    draw = ImageDraw.Draw(image)

    for i in range(0, 512, 16):
        draw.line((i, 0, 512-i, 512), fill="darkblue", width=2)

    draw.text((100, 230), "CV PROJECT TEST", fill="black")

    # 2. Save original and processed images
    image.save("original.png")
    reduce_resolution(image, 112).save("resized.png")
    jpeg_compression(image, 30).save("jpeg_q30.png")
    gaussian_blur(image, 5).save("blur_sigma5.png")

    print("All augmentation tests completed!")


if __name__ == "__main__":
    main()
