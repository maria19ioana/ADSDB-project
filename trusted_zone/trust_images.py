"""Validate image quality without model-specific resizing or padding."""

import hashlib
from collections import defaultdict
from io import BytesIO

from PIL import Image, ImageStat

from trusted_zone.trusted_zone import (
    exclude,
    run_trust
)


# Warning thresholds, not automatic exclusion rules.
MIN_SIDE_WARNING = 128
LOW_CONTRAST_WARNING = 10.0


def inspect_image(raw):
    """Inspect an image and measure its original quality."""

    before = {
        "size_bytes": len(raw)
    }

    try:

        with Image.open(BytesIO(raw)) as image:

            # Fully decode the image to identify unreadable files.
            image.load()

            # Verify the canonical format from the Formatted Zone.
            if image.format != "JPEG" or image.mode != "RGB":
                raise ValueError("Expected RGB JPEG")

            if image.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected EXIF orientation")

            width, height = image.size

            if width <= 0 or height <= 0:
                raise ValueError("Invalid dimensions")

            # Calculate a hash using the actual decoded pixels.
            # This detects duplicates even if their file metadata differs.
            digest = hashlib.sha256()

            digest.update(width.to_bytes(8, "big"))
            digest.update(height.to_bytes(8, "big"))
            digest.update(image.tobytes())

            # Convert a temporary copy to grayscale to measure
            # brightness and contrast.
            stats = ImageStat.Stat(image.convert("L"))

            before.update(
                width=width,
                height=height,
                aspect_ratio=round(width / height, 4),
                mean_brightness=round(stats.mean[0], 4),
                contrast_std=round(stats.stddev[0], 4),
                pixel_hash=digest.hexdigest()
            )

            # Reject completely uniform images because they
            # contain no useful visual detail.
            if all(
                low == high
                for low, high in image.getextrema()
            ):
                raise ValueError("Completely uniform image")

    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError
    ) as error:

        return {
            "output": None,
            "before": before,
            "after": None,
            "flags": [],
            "reason": str(error)
        }

    flags = []

    # Flag small images without automatically excluding them.
    if min(width, height) < MIN_SIDE_WARNING:
        flags.append("low_resolution")

    # Flag images with low variation in their brightness.
    if stats.stddev[0] < LOW_CONTRAST_WARNING:
        flags.append("low_contrast")

    # Keep accepted images unchanged.
    # No resizing, padding or JPEG recompression is performed.
    return {
        "output": raw,
        "before": before,
        "after": dict(before),
        "flags": flags,
        "reason": ""
    }


def resolve_image_duplicates(rows):
    """Remove exact pixel duplicates and reject conflicting labels."""

    groups = defaultdict(list)

    # Group valid images according to their pixel hash.
    for row in rows:

        if row["status"] == "trusted":

            pixel_hash = row["before"]["pixel_hash"]

            groups[pixel_hash].append(row)

    for group in groups.values():

        # A group with one image contains no duplicates.
        if len(group) < 2:
            continue

        species = {
            row["species"] for row in group
        }

        # An identical image associated with different species
        # has potentially incorrect labels.
        if len(species) > 1:

            for row in group:

                exclude(
                    row,
                    "Identical pixels with conflicting species labels"
                )

        else:

            # Sort by pair_id to make the decision reproducible.
            group.sort(
                key=lambda row: row["pair_id"]
            )

            # Keep the first image and exclude the exact duplicates.
            for row in group[1:]:

                exclude(
                    row,
                    "Exact duplicate of " + group[0]["pair_id"]
                )


if __name__ == "__main__":

    run_trust(
        "images",
        "image/jpeg",
        inspect_image,
        resolve_image_duplicates
    )