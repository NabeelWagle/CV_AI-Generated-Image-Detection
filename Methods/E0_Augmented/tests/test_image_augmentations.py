import unittest

from PIL import Image, ImageChops

from augmentation.image_augmentations import gaussian_blur, jpeg_compression, reduce_resolution


def patterned(mode="RGB"):
    image = Image.new("RGB", (64, 48))
    image.putdata([(x * 17 % 256, y * 23 % 256, (x + y) * 31 % 256)
                   for y in range(48) for x in range(64)])
    return image.convert(mode)


class TransformTests(unittest.TestCase):
    def test_default_backward_compatibility(self):
        from io import BytesIO
        from PIL import ImageFilter
        image = patterned().resize((512, 512))
        expected = image.resize((112, 112), Image.Resampling.BICUBIC).resize(image.size, Image.Resampling.BICUBIC)
        self.assertEqual(expected.tobytes(), reduce_resolution(image).tobytes())
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=65)
            buffer.seek(0)
            with Image.open(buffer) as old:
                self.assertEqual(old.convert("RGB").tobytes(), jpeg_compression(image).tobytes())
        self.assertEqual(image.filter(ImageFilter.GaussianBlur(3)).tobytes(), gaussian_blur(image).tobytes())

    def test_dimensions_interpolation_and_identity(self):
        image = patterned()
        for down in ("nearest", "bilinear", "bicubic", "lanczos"):
            reduced = reduce_resolution(image, (16, 12), downsampling=down, restore_size=False)
            self.assertEqual((16, 12), reduced.size)
            self.assertEqual(image.resize((16, 12), getattr(Image.Resampling, down.upper())).tobytes(), reduced.tobytes())
        result = reduce_resolution(image, (16, 12), upsampling="nearest")
        expected = image.resize((16, 12), Image.Resampling.BICUBIC).resize(image.size, Image.Resampling.NEAREST)
        self.assertEqual(result.tobytes(), expected.tobytes())
        self.assertEqual(image.tobytes(), gaussian_blur(image, 0).tobytes())

    def test_modes_input_preservation_and_repeatability(self):
        for mode in ("RGB", "L", "RGBA"):
            image = patterned(mode)
            before = image.tobytes()
            for transform in (lambda im: reduce_resolution(im, (16, 12)),
                              lambda im: jpeg_compression(im, 30),
                              lambda im: gaussian_blur(im, 2)):
                first, second = transform(image), transform(image)
                self.assertIsNot(image, first)
                self.assertEqual(image.size, first.size)
                self.assertEqual(first.tobytes(), second.tobytes())
                self.assertEqual(before, image.tobytes())
            self.assertEqual("RGB", jpeg_compression(image).mode)

    def test_effects_and_strength(self):
        image = patterned()
        for result in (reduce_resolution(image, 12), jpeg_compression(image, 10), gaussian_blur(image, 2)):
            self.assertIsNotNone(ImageChops.difference(image, result).getbbox())
        self.assertNotEqual(jpeg_compression(image, 10).tobytes(), jpeg_compression(image, 90).tobytes())
        self.assertNotEqual(gaussian_blur(image, 1).tobytes(), gaussian_blur(image, 3).tobytes())

    def test_invalid_parameters(self):
        image = patterned()
        for size in (0, -1, True, 1.5, (1, 0), (1,), (1, 2, 3), (65, 12)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                reduce_resolution(image, size)
        for quality in (0, 96, True, 1.5, "30"):
            with self.assertRaises(ValueError):
                jpeg_compression(image, quality)
        for sigma in (-1, True, "2", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gaussian_blur(image, sigma)
        for kwargs in ({"downsampling": "bad"}, {"upsampling": None}, {"restore_size": 1}):
            with self.assertRaises(ValueError):
                reduce_resolution(image, 12, **kwargs)
        for sampling in (-1, 3, True, "2"):
            with self.assertRaises(ValueError):
                jpeg_compression(image, subsampling=sampling)


if __name__ == "__main__":
    unittest.main()
