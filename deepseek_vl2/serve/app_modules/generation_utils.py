# Copyright (c) 2023-2024 DeepSeek.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Lightweight generation and image helpers, without Gradio or model dependencies."""
import base64
import html
import io

from PIL import Image

MAX_IMAGE_SIZE = 800
MIN_IMAGE_SIZE = 400


def strip_stop_words(x, stop_words):
    end = len(x)
    for w in stop_words:
        index = x.find(w)
        if index != -1:
            end = min(end, index)
    return x[:end].strip()


def pil_to_base64(
    image: Image.Image,
    alt: str = "user upload image",
    resize: bool = True,
    max_size: int = MAX_IMAGE_SIZE,
    min_size: int = MIN_IMAGE_SIZE,
    format: str = "JPEG",
    quality: int = 95
) -> str:

    if resize:
        width, height = image.size
        scale = min(1, max_size / max(width, height), min_size / min(width, height))
        # A very narrow image must retain at least one pixel on each axis.
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))

    # JPEG does not support alpha or indexed-color modes. Composite transparent
    # pixels onto a white background instead of failing on common PNG uploads.
    if format.upper() == "JPEG":
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        elif image.mode not in ("RGB", "L", "CMYK"):
            image = image.convert("RGB")

    buffered = io.BytesIO()
    image.save(buffered, format=format, quality=quality)
    img_b64_str = base64.b64encode(buffered.getvalue()).decode()
    mime_type = Image.MIME.get(format.upper(), f"image/{format.lower()}")
    img_str = f'<img src="data:{mime_type};base64,{img_b64_str}" alt="{html.escape(alt, quote=True)}" />'

    return img_str


