"""Tests for the image previews shown in the Gradio demo."""

import base64
import io
import unittest

from PIL import Image

from deepseek_vl2.serve.app_modules.generation_utils import pil_to_base64


class ImagePreviewTests(unittest.TestCase):
    def decode_preview(self, image, **kwargs):
        html = pil_to_base64(image, **kwargs)
        uri = html.split('src="', 1)[1].split('"', 1)[0]
        header, data = uri.split(",", 1)
        with Image.open(io.BytesIO(base64.b64decode(data))) as decoded:
            return header, decoded.format, decoded.size

    def test_extreme_aspect_ratios(self):
        for size, expected in [((1, 2000), (1, 800)), ((2000, 1), (800, 1))]:
            with self.subTest(size=size):
                _, _, result = self.decode_preview(Image.new("RGB", size))
                self.assertEqual(result, expected)

    def test_alt_text_cannot_break_attribute(self):
        preview = pil_to_base64(Image.new("RGB", (10, 10)), alt='a" <b> & c')
        self.assertIn('alt="a&quot; &lt;b&gt; &amp; c"', preview)

    def test_regular_image_stays_within_limits(self):
        _, _, result = self.decode_preview(Image.new("RGB", (1600, 800)))
        self.assertEqual(result, (800, 400))

    def test_data_uri_matches_encoded_format(self):
        for fmt, header in [("JPEG", "data:image/jpeg;base64"),
                            ("PNG", "data:image/png;base64")]:
            with self.subTest(fmt=fmt):
                actual, decoded_fmt, size = self.decode_preview(
                    Image.new("RGB", (20, 10)), resize=False, format=fmt
                )
                self.assertEqual(actual, header)
                self.assertEqual(decoded_fmt, fmt)
                self.assertEqual(size, (20, 10))

    def test_jpeg_preview_accepts_transparent_and_palette_images(self):
        palette = Image.new("P", (10, 10))
        palette.putpalette([255, 0, 0] + [0, 0, 0] * 255)
        palette.info["transparency"] = 0
        for image in (Image.new("RGBA", (10, 10), (255, 0, 0, 0)),
                      Image.new("LA", (10, 10), (0, 0)), palette):
            with self.subTest(mode=image.mode):
                html = pil_to_base64(image, resize=False)
                uri = html.split('src="', 1)[1].split('"', 1)[0]
                with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as decoded:
                    self.assertEqual(decoded.format, "JPEG")
                    self.assertEqual(decoded.size, (10, 10))
                    self.assertEqual(decoded.getpixel((5, 5)), (255, 255, 255))

    def test_png_preview_preserves_alpha(self):
        image = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
        html = pil_to_base64(image, resize=False, format="PNG")
        uri = html.split('src="', 1)[1].split('"', 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as decoded:
            self.assertEqual(decoded.getpixel((5, 5)), (255, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
