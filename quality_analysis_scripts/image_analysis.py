"""Image-specific quality profiles and implications for fine-tuning."""

import pandas as pd

from quality_analysis_scripts.quality_common import (
    get_context,
    read_quality,
    flag_count,
    quality_summary,
    profile_quality,
    markdown_table,
    exclusion_table
)


# Define the numerical image quality metrics.
METRICS = {
    "width": "Width (pixels)",
    "height": "Height (pixels)",
    "aspect_ratio": "Aspect ratio",
    "size_bytes": "File size (bytes)",
    "mean_brightness": "Mean brightness (0–255)",
    "contrast_std": "Contrast standard deviation"
}


def analyze_images(images, report_dir):
    """Analyze the Formatted and Trusted image datasets."""

    accepted = images[
        images["status"].eq("trusted")
    ]

    # Calculate acceptance and cleaning statistics.
    summary = quality_summary(images)

    # Generate descriptive profiles and distribution plots.
    comparison = profile_quality(
        images,
        METRICS,
        report_dir,
        "image"
    )

    # Verify that accepted images were preserved unchanged.
    changed = int(
        (
            accepted["formatted_sha256"]
            != accepted["trusted_sha256"]
        ).sum()
    )

    # Count quality warnings affecting the accepted images.
    low_res = flag_count(
        accepted,
        "low_resolution"
    )

    low_contrast = flag_count(
        accepted,
        "low_contrast"
    )

    # Count exact duplicates and conflicting species labels.
    exact = int(
        images["reason"]
        .str.startswith("Exact duplicate of ")
        .sum()
    )

    conflict = int(
        images["reason"].eq(
            "Identical pixels with conflicting species labels"
        ).sum()
    )

    # Interpret the image integrity results.
    if changed:

        integrity = (
            f"WARNING: {changed} retained image checksums differ; "
            "investigate before training."
        )

    else:

        integrity = (
            "All retained image checksums match the Formatted Zone."
            if len(accepted)
            else "No retained images."
        )

    # Prepare the image section of the combined report.
    return "\n".join([

        "## Image quality",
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

        "![Image distributions](plots/image_distributions.png)",
        "",

        "### Exclusions",
        "",

        exclusion_table(images),

        "",

        "### Interpretation and implications",
        "",

        f"- {integrity} Differences between A and B therefore "
        "reflect filtering; the intended B-to-C result is "
        "no change in the original visual data.",

        f"- {exact} exact duplicate images and {conflict} images "
        "with conflicting species labels were excluded. "
        "Exact pixel hashing reduces redundancy and one possible "
        "leakage risk, but it does not detect near-duplicates.",

        f"- {low_res} retained images triggered the low-resolution "
        f"warning and {low_contrast} triggered the low-contrast "
        "warning. These are screening heuristics, not proof "
        "of unusable images. Inspect flagged images before "
        "deciding whether stronger filtering is justified.",

        "- Image size and aspect-ratio variability motivate "
        "consistent preprocessing at model input. Resizing "
        "is not a Trusted Zone correction.",

        "- The brightness and contrast profiles inform "
        "augmentation choices. Do not blindly apply aggressive "
        "color transformations because color and plumage are "
        "important to bird descriptions. Verify that augmentation "
        "preserves caption meaning and apply it only to training data.",

        ""
    ])


if __name__ == "__main__":

    config, report_dir = get_context()

    images = read_quality(
        report_dir,
        "image_quality.csv",
        config
    )

    print(
        analyze_images(images, report_dir)
    )