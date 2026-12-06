from io import BytesIO

from PIL import Image, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "PNG"}


def load_uploaded_image(uploaded_file):
    try:
        uploaded_file.seek(0)
        image = Image.open(BytesIO(uploaded_file.getvalue()))
        image.load()

        if image.format not in SUPPORTED_FORMATS:
            return None, "Unsupported image format. Please upload a JPG, JPEG, or PNG file."

        return image, None
    except (UnidentifiedImageError, OSError):
        return None, "The selected file is not a valid image. Please upload a JPG or PNG file."


def get_image_details(uploaded_file, image):
    width, height = image.size

    channel_count = {
        "1": 1,
        "L": 1,
        "LA": 2,
        "RGB": 3,
        "RGBA": 4,
        "P": 1,
        "CMYK": 4,
        "YCbCr": 3,
    }.get(image.mode, "N/A")

    mode_description = {
        "1": "Binary",
        "L": "Grayscale",
        "LA": "Grayscale + alpha",
        "P": "Palette",
        "RGB": "RGB",
        "RGBA": "RGBA",
        "CMYK": "CMYK",
        "YCbCr": "YCbCr",
    }.get(image.mode, image.mode)

    size_kb = uploaded_file.size / 1024

    return [
        ("File name", uploaded_file.name),
        ("File format", image.format),
        ("Dimensions", f"{width} × {height} px"),
        ("Width", f"{width} px"),
        ("Height", f"{height} px"),
        ("Color mode", mode_description),
        ("Color channels", str(channel_count)),
        ("File size", f"{size_kb:.1f} KB"),
    ]
