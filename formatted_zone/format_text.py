"""Standardize original descriptions to UTF-8 text."""

import codecs

from formatted_zone.formatted_zone import run_formatter


def format_text(raw):
    """Return canonical UTF-8 bytes and formatting information."""

    # Detect explicit encoding markers.
    # Check UTF-32 before UTF-16 because their markers can overlap.
    if raw.startswith((
        codecs.BOM_UTF32_LE,
        codecs.BOM_UTF32_BE
    )):
        encoding = "utf-32"

    elif raw.startswith((
        codecs.BOM_UTF16_LE,
        codecs.BOM_UTF16_BE
    )):
        encoding = "utf-16"

    elif raw.startswith(codecs.BOM_UTF8):

        encoding = "utf-8-sig"

    else:

        # The default encoding is UTF-8.
        # ASCII text is also compatible with UTF-8.
        encoding = "utf-8"

    # Decode strictly instead of guessing an unknown encoding.
    text = raw.decode(encoding)

    # Standardize Windows and older Mac line endings.
    # Preserve all original caption lines.
    text = text.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    )

    # Convert the text to UTF-8 without a byte order mark.
    data = text.encode("utf-8")

    # Determine whether the original bytes were changed.
    action = (
        "copied" if data == raw else "converted"
    )

    # Record the original and canonical encodings.
    details = {
        "source-encoding": encoding,
        "canonical-format": "txt-utf8"
    }

    return data, action, details


if __name__ == "__main__":

    run_formatter(
        "text",
        ".txt",
        "text/plain; charset=utf-8",
        format_text
    )