"""Run both modality analyses and write one consolidated quality report."""

import logging

from quality_analysis_scripts.quality_common import (
    get_context,
    read_quality,
    quality_summary,
    markdown_table,
    numeric
)

from quality_analysis_scripts.image_analysis import analyze_images
from quality_analysis_scripts.text_analysis import analyze_text

import matplotlib.pyplot as plt
import pandas as pd


def analyze_coverage(images, texts, report_dir):
    """Measure the availability of valid image-text pairs."""

    # Select the necessary text information.
    text_records = texts[[
        "pair_id",
        "species",
        "status"
    ]].copy()

    text_records["after_nonempty_lines"] = numeric(
        texts,
        "after_nonempty_lines"
    )

    # Match the original image and text records using pair_id.
    # Each identifier must correspond to exactly one image
    # and one text file.
    joined = images[[
        "pair_id",
        "species",
        "status"
    ]].merge(
        text_records,
        on="pair_id",
        how="outer",
        suffixes=("_image", "_text"),
        indicator=True,
        validate="one_to_one"
    )

    # Verify that original image and text identifiers match.
    if not joined["_merge"].eq("both").all():

        raise ValueError(
            "Original image and text identifiers do not match"
        )

    # Verify that matching assets belong to the same species.
    if not joined["species_image"].eq(
        joined["species_text"]
    ).all():

        raise ValueError(
            "Conflicting species for the same pair_id"
        )

    # Identify accepted images and text files.
    joined["image_ok"] = joined["status_image"].eq("trusted")

    joined["text_ok"] = joined["status_text"].eq("trusted")

    # A complete pair requires both assets to be accepted.
    joined["complete"] = (
        joined["image_ok"]
        & joined["text_ok"]
    )

    # Identify missing modalities after quality processing.
    joined["image_only"] = (
        joined["image_ok"]
        & ~joined["text_ok"]
    )

    joined["text_only"] = (
        ~joined["image_ok"]
        & joined["text_ok"]
    )

    joined["neither"] = (
        ~joined["image_ok"]
        & ~joined["text_ok"]
    )

    # Count the usable captions associated with complete pairs.
    captions = pd.to_numeric(
        joined["after_nonempty_lines"],
        errors="coerce"
    )

    if captions[joined["complete"]].isna().any():

        raise ValueError(
            "Missing caption count for a complete pair"
        )

    joined["usable_captions"] = captions.where(
        joined["complete"],
        0
    )

    # Calculate quality coverage separately for every bird species.
    coverage = joined.groupby(
        "species_image",
        sort=True
    ).agg(
        original_pairs=("pair_id", "size"),
        accepted_images=("image_ok", "sum"),
        accepted_texts=("text_ok", "sum"),
        complete_pairs=("complete", "sum"),
        image_only=("image_only", "sum"),
        text_only=("text_only", "sum"),
        neither=("neither", "sum"),
        usable_captions=("usable_captions", "sum")
    ).reset_index().rename(
        columns={"species_image": "species"}
    )

    # Calculate the percentage of retained pairs for each species.
    coverage["pair_retention_pct"] = (
        100
        * coverage["complete_pairs"]
        / coverage["original_pairs"]
    )

    coverage.to_csv(
        report_dir / "species_coverage.csv",
        index=False
    )

    # Plot original versus complete trusted pairs per species.
    fig, ax = plt.subplots(
        figsize=(11, max(5, len(coverage) * 0.27))
    )

    ax.barh(
        coverage["species"],
        coverage["original_pairs"],
        color="#cbd5e1",
        label="Original pairs"
    )

    ax.barh(
        coverage["species"],
        coverage["complete_pairs"],
        color="#16803c",
        label="Complete trusted pairs"
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Number of image-text pairs"
    )

    ax.set_title(
        "Species coverage before and after quality processing"
    )

    ax.legend(loc="lower right")

    fig.tight_layout()

    fig.savefig(
        report_dir / "plots" / "species_coverage.png",
        dpi=180
    )

    plt.close(fig)

    # Calculate overall pair availability.
    total = int(
        coverage["original_pairs"].sum()
    )

    complete = int(
        coverage["complete_pairs"].sum()
    )

    minimum = int(
        coverage["complete_pairs"].min()
    )

    maximum = int(
        coverage["complete_pairs"].max()
    )

    # Count the species affected by asset exclusions.
    affected = int(
        (
            coverage["complete_pairs"]
            < coverage["original_pairs"]
        ).sum()
    )

    empty = int(
        coverage["complete_pairs"].eq(0).sum()
    )

    caption_count = int(
        coverage["usable_captions"].sum()
    )

    # Assess whether the quality processes affected class balance.
    balance = (
        "The retained pair count remains balanced across species."
        if minimum == maximum and complete > 0
        else
        "Pair counts are unequal or no pairs remain. Investigate "
        "coverage before designing the stratified splits and "
        "report any imbalance."
    )

    # Prepare the coverage section of the final report.
    return "\n".join([

        "## Image-text availability and species coverage",
        "",

        f"- Original image-text identifiers: {total}",

        f"- Complete accepted pairs: {complete} "
        f"({100 * complete / total:.2f}%)",

        f"- Accepted image only: "
        f"{int(coverage['image_only'].sum())}",

        f"- Accepted text only: "
        f"{int(coverage['text_only'].sum())}",

        f"- Neither accepted: "
        f"{int(coverage['neither'].sum())}",

        f"- Available caption lines for complete pairs: "
        f"{caption_count}",

        f"- Species with losses: {affected}; "
        f"species with no complete pairs: {empty}",

        f"- Complete pairs per species: "
        f"minimum {minimum}, maximum {maximum}.",

        "",

        "![Species coverage](plots/species_coverage.png)",
        "",

        f"**Interpretation:** {balance} This is an identifier-level "
        "availability check, not proof of semantic image-caption "
        "alignment. It does not create, split or augment "
        "the training dataset.",

        "",

        "All complete pairs should undergo the analytical-zone "
        "preparation and pair-quality checks before training. "
        "Split at image level, and keep every caption and any "
        "later augmented variants of an image in its assigned split.",

        ""
    ])


def main():

    # Locate the quality reports for the configured dataset version.
    config, report_dir = get_context()

    # Configure console and file logging.
    log_dir = report_dir.parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                log_dir / "quality_analysis.log",
                encoding="utf-8"
            )
        ]
    )

    logger = logging.getLogger(__name__)

    # Load the reports produced by the Trusted Zone scripts.
    images = read_quality(
        report_dir,
        "image_quality.csv",
        config
    )

    texts = read_quality(
        report_dir,
        "text_quality.csv",
        config
    )

    logger.info(
        "Loaded %d image and %d text quality records",
        len(images),
        len(texts)
    )

    # Execute the independent modality analyses.
    image_section = analyze_images(
        images,
        report_dir
    )

    text_section = analyze_text(
        texts,
        report_dir
    )

    # Assess the coverage of complete accepted pairs.
    coverage_section = analyze_coverage(
        images,
        texts,
        report_dir
    )

    # Create an overall quality summary.
    summary = pd.DataFrame([

        {
            "Modality": "Images",
            **quality_summary(images)
        },

        {
            "Modality": "Text files",
            **quality_summary(texts)
        }

    ])

    summary.to_csv(
        report_dir / "quality_summary.csv",
        index=False
    )

    # Combine the different results into one Markdown report.
    sections = [

        f"# Trusted Zone quality report — "
        f"{config['dataset_version']}",

        "",

        "## Overall assessment",
        "",

        markdown_table(summary),

        "",

        "A = all formatted assets with available measurements. "
        "B = retained assets before cleaning. "
        "C = those same retained assets after cleaning. "
        "Missing metrics are not replaced with zeros. "
        "C minus B is the mean paired change; the distribution "
        "plots show percentages of measured assets.",

        "",

        image_section,

        text_section,

        coverage_section,

        "## Limitations and next steps",
        "",

        "These checks measure file integrity, structural quality, "
        "exact duplicates and coverage, not model accuracy or "
        "semantic correctness. Inspect flagged assets and samples "
        "of image-caption pairs. Detecting near-duplicates, "
        "verifying alignment and controlling data leakage belong "
        "to the subsequent analytical preparation. Use these profiles "
        "to justify the training preprocessing and augmentation "
        "decisions, and evaluate their impact experimentally.",

        ""
    ]

    # Write a temporary report first to prevent incomplete outputs.
    report = report_dir / "quality_report.md"
    temporary = report.with_suffix(".tmp")

    temporary.write_text(
        "\n".join(sections),
        encoding="utf-8"
    )

    temporary.replace(report)

    logger.info(
        "Quality summary:\n%s",
        summary.to_string(index=False)
    )

    logger.info(
        "Combined report: %s",
        report
    )


if __name__ == "__main__":

    main()