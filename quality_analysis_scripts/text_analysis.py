"""Caption-specific quality profiles and implications for CLIP."""

import pandas as pd

from quality_analysis_scripts.quality_common import (
    get_context,
    read_quality,
    numeric,
    flag_count,
    quality_summary,
    profile_quality,
    markdown_table,
    exclusion_table
)


# Define the numerical text quality metrics.
METRICS = {
    "size_bytes": "File size (bytes)",
    "characters": "Characters per file",
    "words": "Words per file",
    "lines": "Lines per file",
    "nonempty_lines": "Nonempty lines per file",
    "blank_lines": "Blank lines per file",
    "mean_words_per_caption": "Mean words per nonempty line (per file)"
}


def analyze_text(texts, report_dir):
    """Analyze caption cleaning without creating training pairs."""

    accepted = texts[
        texts["status"].eq("trusted")
    ]

    # Calculate acceptance and cleaning statistics.
    summary = quality_summary(texts)

    # Generate descriptive profiles and distribution plots.
    comparison = profile_quality(
        texts,
        METRICS,
        report_dir,
        "text"
    )

    # Define the cleaning operations performed in trust_text.py.
    operations = {
        "blank_lines_removed": "Blank lines removed",
        "duplicate_captions_removed": "Duplicate captions removed",
        "nontext_lines_removed": "Nontext lines removed",
        "whitespace_lines_normalized":
            "Retained lines with normalized whitespace"
    }

    cleaning = {}

    # Count cleaning operations actually applied to retained assets.
    for column, label in operations.items():

        values = numeric(accepted, column)

        if values.isna().any():
            raise ValueError(
                f"Missing retained cleaning count: {column}"
            )

        cleaning[label] = int(values.sum())

    # Save a separate summary of the cleaning operations.
    pd.DataFrame(
        list(cleaning.items()),
        columns=["Operation", "Count"]
    ).to_csv(
        report_dir / "text_cleaning_summary.csv",
        index=False
    )

    # Count nonempty lines before cleaning.
    # Only retained files are included in this comparison.
    before_lines = int(
        numeric(
            accepted,
            "before_nonempty_lines"
        ).sum()
    )

    # Count usable caption lines after cleaning.
    final_captions = int(
        numeric(
            accepted,
            "after_nonempty_lines"
        ).sum()
    )

    # Count text files containing quality warnings.
    short = flag_count(
        accepted,
        "short_caption"
    )

    repeated = flag_count(
        accepted,
        "identical_description_file"
    )

    # Calculate the reduction caused by cleaning.
    removed = before_lines - final_captions

    reduction = (
        f"{100 * removed / before_lines:.2f}%"
        if before_lines
        else "not applicable"
    )

    # Prepare the text section of the combined Markdown report.
    return "\n".join([

        "## Text quality",
        "",

        markdown_table(
            pd.DataFrame(
                list(summary.items()),
                columns=["Decision", "Count"]
            )
        ),

        "",

        "### Descriptive comparison",
        "",

        markdown_table(comparison),

        "",

        "![Text distributions](plots/text_distributions.png)",
        "",

        "### Cleaning operations (retained files)",
        "",

        markdown_table(
            pd.DataFrame(
                list(cleaning.items()),
                columns=["Operation", "Count"]
            )
        ),

        "",

        "### Exclusions",
        "",

        exclusion_table(texts),

        "",

        "### Interpretation and implications",
        "",

        f"- Retained files contain {before_lines} nonempty lines "
        f"before cleaning and {final_captions} usable caption lines "
        f"afterwards. The reduction of {removed} ({reduction}) "
        "describes the effect of cleaning, separately "
        "from file exclusions.",

        f"- {summary['Cleaned']} retained text files changed; "
        f"{summary['Unchanged']} did not. A small change is "
        "acceptable if the source captions were already clean. "
        "Do not remove useful descriptions just to obtain "
        "a larger numerical improvement.",

        f"- {short} retained files contain at least one short "
        f"caption; {repeated} retained files belong to "
        "identical-description groups. Similar descriptions "
        "may be legitimate for visually similar birds, "
        "so these files were not automatically removed.",

        "- Individual caption boundaries were preserved. "
        "All captions associated with the same image must later "
        "remain in the same split. Identical captions can also "
        "introduce ambiguous negatives in contrastive learning.",

        "- Word counts are descriptive, not CLIP token counts. "
        "Verify token lengths with the actual training tokenizer "
        "in the analytical zone.",

        "- Text cleaning cannot verify whether a caption "
        "accurately describes its image. Pair-level semantic "
        "verification is a later requirement.",

        ""
    ])


if __name__ == "__main__":

    config, report_dir = get_context()

    texts = read_quality(
        report_dir,
        "text_quality.csv",
        config
    )

    print(
        analyze_text(texts, report_dir)
    )