"""Clean captions conservatively without changing their meaning."""

import unicodedata
from collections import defaultdict

from trusted_zone.trusted_zone import run_trust


# Flag very short captions without automatically excluding them.
MIN_WORDS_WARNING = 3


def caption_lines(text):
    """Return individual caption lines."""

    if not text:
        return []

    # A final newline does not represent an additional empty caption.
    if text.endswith("\n"):
        text = text[:-1]

    return text.split("\n")


def text_metrics(text):
    """Calculate descriptive metrics for the text."""

    lines = caption_lines(text)

    nonempty = [
        line for line in lines
        if line.strip()
    ]

    return {
        "size_bytes": len(text.encode("utf-8")),
        "characters": len(text),
        "words": len(text.split()),
        "lines": len(lines),
        "nonempty_lines": len(nonempty),
        "blank_lines": len(lines) - len(nonempty),

        # Calculate the average number of words per nonempty caption.
        "mean_words_per_caption": round(
            sum(
                len(line.split())
                for line in nonempty
            ) / len(nonempty),
            4
        ) if nonempty else 0
    }


def inspect_text(raw):
    """Validate a text file and clean its individual captions."""

    before = {
        "size_bytes": len(raw)
    }

    try:

        # Decode the canonical UTF-8 text.
        text = raw.decode("utf-8")

        # Measure the original text before cleaning.
        before = text_metrics(text)

        # Verify the canonical format.
        if text.startswith("\ufeff") or "\r" in text:

            raise ValueError(
                "Expected canonical UTF-8 text with LF endings"
            )

        # Reject unexpected control characters.
        # Newlines and tabs are allowed.
        if any(
            unicodedata.category(char) == "Cc"
            and char not in ("\n", "\t")
            for char in text
        ):
            raise ValueError("Unexpected control character")

    except (UnicodeError, ValueError) as error:

        return {
            "output": None,
            "before": before,
            "after": None,
            "flags": [],
            "reason": str(error)
        }

    cleaned = []
    seen = set()

    removed_blank = 0
    removed_duplicate = 0
    removed_nontext = 0
    trimmed = 0

    # Process each description independently.
    for original in caption_lines(text):

        # Remove unnecessary whitespace without changing
        # capitalization, spelling or punctuation.
        line = " ".join(original.split())

        # Remove empty caption lines.
        if not line:

            removed_blank += 1
            continue

        # Remove lines that contain no alphabetic characters.
        if not any(char.isalpha() for char in line):

            removed_nontext += 1
            continue

        # Remove repeated captions within the same file.
        if line in seen:

            removed_duplicate += 1
            continue

        # Count captions whose whitespace was normalized.
        if line != original:

            trimmed += 1

        # Keep the useful caption.
        cleaned.append(line)
        seen.add(line)

    # Record exactly what the cleaning process removed.
    details = {
        "blank_lines_removed": removed_blank,
        "duplicate_captions_removed": removed_duplicate,
        "nontext_lines_removed": removed_nontext,
        "whitespace_lines_normalized": trimmed
    }

    # Exclude files that contain no useful descriptions.
    if not cleaned:

        return {
            "output": None,
            "before": before,
            "after": None,
            "flags": [],
            "reason": "No usable captions",
            **details
        }

    # Reconstruct the text while preserving caption boundaries.
    clean_text = "\n".join(cleaned)

    # Preserve the final newline if it originally existed.
    # Avoid recording meaningless one-character changes.
    if text.endswith("\n"):
        clean_text += "\n"

    flags = []

    # Flag short captions but preserve potentially useful information.
    if any(
        len(line.split()) < MIN_WORDS_WARNING
        for line in cleaned
    ):
        flags.append("short_caption")

    # Return the cleaned content and comparable quality metrics.
    return {
        "output": clean_text.encode("utf-8"),
        "before": before,
        "after": text_metrics(clean_text),
        "flags": flags,
        "reason": "",
        **details
    }


def flag_duplicate_text_files(rows):
    """Identify identical cleaned text files across different images."""

    groups = defaultdict(list)

    for row in rows:

        if row["status"] == "trusted":

            groups[row["trusted_sha256"]].append(row)

    for group in groups.values():

        if len(group) > 1:

            # Identical descriptions may legitimately describe
            # different photographs of similar birds.
            # Flag the files instead of removing them.
            for row in group:

                row["flags"].append(
                    "identical_description_file"
                )


if __name__ == "__main__":

    run_trust(
        "text",
        "text/plain; charset=utf-8",
        inspect_text,
        flag_duplicate_text_files
    )