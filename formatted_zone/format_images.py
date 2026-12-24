"""Standardize original images to RGB JPEG"""

from io import BytesIO

from PIL import Image, ImageOps

from formatted_zone.formatted_zone import run_formatter


def format_image(raw):
    """Return canonical image bytes and formatting information."""

    with Image.open(BytesIO(raw)) as image:

        # Decode the image to ensure it can be processed.
        image.load()

        # Record the original image format and color mode.
        source_format = image.format
        source_mode = image.mode

        # Read the original EXIF orientation.
        orientation = image.getexif().get(274, 1)

        details = {
            "source-format": source_format or "unknown",
            "source-mode": source_mode,
            "canonical-format": "jpeg-rgb"
        }

        # Avoid unnecessary lossy recompression.
        # If the image already satisfies our canonical format,
        # preserve its exact original bytes.
        if (
            source_format == "JPEG"
            and source_mode == "RGB"
            and orientation == 1
        ):
            return raw, "copied", details

        # Apply the recorded EXIF orientation before conversion.
        oriented = ImageOps.exif_transpose(image)

        # JPEG cannot store transparency.
        # Replace transparent areas with a white background.
        if (
            "A" in oriented.getbands()
            or "transparency" in oriented.info
        ):

            rgba = oriented.convert("RGBA")

            clean = Image.new(
                "RGB",
                rgba.size,
                "white"
            )

            clean.paste(
                rgba,
                mask=rgba.getchannel("A")
            )

        else:

            # Standardize the image color mode.
            clean = oriented.convert("RGB")

        # Keep the original spatial resolution.
        # Do not resize, pad or augment images here.
        output = BytesIO()

        # Use a high JPEG quality and avoid chroma subsampling
        # to reduce information loss during necessary conversions.
        clean.save(
            output,
            format="JPEG",
            quality=95,
            subsampling=0
        )

        return (
            output.getvalue(),
            "converted",
            details
        )


if __name__ == "__main__":

    run_formatter(
        "images",
        ".jpg",
        "image/jpeg",
        format_image
    )