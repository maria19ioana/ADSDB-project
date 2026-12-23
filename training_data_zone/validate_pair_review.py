"""Validate manual review decisions and store a reproducible quality record."""

import csv
import json
from collections import Counter
from io import StringIO

from training_data_zone.training_data_zone import (
    PROJECT_DIR,
    TRAINING_BUCKET,
    get_minio_client,
    configure_logging,
    load_config,
    load_candidate_manifest,
    manifest_key,
    read_object,
    sha256,
    save_manifest
)

from training_data_zone.prepare_pair_review import (
    load_screening,
    select_reviews
)


# Expected columns in the completed review CSV.
COLUMNS = [
    "review_id",
    "decision",
    "notes",
    "review_type",
    "species",
    "reasons",
    "plan_sha256"
]

# Valid decisions for caption and duplicate reviews.
CAPTION_DECISIONS = (
    "match", "mismatch", "unusable", "uncertain"
)

DUPLICATE_DECISIONS = (
    "duplicate", "distinct", "uncertain"
)

REASONS = (
    "representative_sample",
    "short_caption",
    "encoding_warning",
    "repeated_caption"
)


def load_review_plan(
    s3, config, candidate, candidate_key, candidate_hash
):

    """Verify the plan and its connection to the previous manifests."""

    version = config["dataset_version"]

    # Load and verify the screening manifest.
    screening, screening_key, screening_hash = load_screening(
        s3,
        version,
        candidate,
        candidate_key,
        candidate_hash
    )

    # Read the original manual review plan.
    key = manifest_key(version, "pair_review_plan.json")

    raw, response = read_object(
        s3,
        TRAINING_BUCKET,
        key
    )

    checksum = sha256(raw)
    plan = json.loads(raw)

    # Check the plan integrity and both parent references.
    if (
        response.get("Metadata", {}).get("sha256") != checksum
        or response.get("Metadata", {}).get("dataset-version")
        != version
        or response.get("ContentType") != "application/json"
        or plan["dataset_version"] != version
        or plan["schema_version"] != 1
        or plan["artifact_type"] != "manual_pair_review_plan"
        or plan["source_candidate"] != {
            "bucket": TRAINING_BUCKET,
            "key": candidate_key,
            "sha256": candidate_hash
        }
        or plan["source_screening"] != {
            "bucket": TRAINING_BUCKET,
            "key": screening_key,
            "sha256": screening_hash
        }
    ):
        raise ValueError(
            "Review plan integrity or lineage mismatch"
        )

    # Reproduce the original selection to ensure that the cases
    # selected for manual review have not changed.
    captions, duplicates = select_reviews(
        candidate,
        screening,
        config["random_seed"]
    )

    if (
        captions != plan["caption_reviews"]
        or duplicates != plan["duplicate_reviews"]
    ):
        raise ValueError(
            "The review plan differs from the original selection"
        )

    return plan, key, checksum


def read_decisions(raw, logger):

    """Read the CSV and handle the known extra Excel header."""

    reader = csv.reader(
        StringIO(raw.decode("utf-8-sig"), newline="")
    )

    header = next(reader, [])

    # Excel may add generic column names above the actual header.
    if header == [
        f"Column{i}" for i in range(1, len(COLUMNS) + 1)
    ]:
        logger.info("Ignoring the extra Excel header")

        header = next(reader, [])

    # Ensure that the original column names are preserved.
    if header != COLUMNS:
        raise ValueError(
            "Unexpected CSV header. Preserve the original columns."
        )

    decisions = {}

    for values in reader:

        # Ignore completely empty rows.
        if not values or not any(values):
            continue

        # Each review must contain the expected number of fields.
        if len(values) != len(COLUMNS):
            raise ValueError("Incorrect number of CSV columns")

        row = dict(zip(COLUMNS, values))

        identifier = row["review_id"]

        # Every review identifier must appear exactly once.
        if identifier in decisions:
            raise ValueError(
                f"Duplicated review ID: {identifier}"
            )

        decisions[identifier] = row

    return decisions


def validate_decisions(plan, checksum, decisions):

    """Check that every decision belongs to the correct review case."""

    caption_reviews = []
    duplicate_reviews = []

    expected = {}

    # Identify all expected caption reviews from the original plan.
    for row in plan["caption_reviews"]:

        expected[row["review_id"]] = (
            row,
            "caption",
            row["species"],
            "; ".join(row["reasons"])
        )

    # Identify all expected near-duplicate reviews.
    for row in plan["duplicate_reviews"]:

        expected[row["review_id"]] = (
            row,
            "near_duplicate",
            row["left_species"] + " / " + row["right_species"],
            "perceptual_hash_warning"
        )

    # Identify missing or unexpected review identifiers.
    missing = expected.keys() - decisions.keys()

    unexpected = decisions.keys() - expected.keys()

    if missing or unexpected:
        raise ValueError(
            f"Missing reviews: {sorted(missing)}; "
            f"Unexpected reviews: {sorted(unexpected)}"
        )

    # Validate each completed review.
    for identifier, (
        original, kind, species, reasons
    ) in expected.items():

        row = decisions[identifier]

        # Verify the fields that the reviewer should not modify.
        if (
            row["plan_sha256"] != checksum
            or row["review_type"] != kind
            or row["species"] != species
            or row["reasons"] != reasons
        ):
            raise ValueError(
                f"Review metadata changed: {identifier}"
            )

        # Remove accidental spaces and normalize capitalization.
        decision = row["decision"].strip().lower()

        # Select the appropriate set of valid decisions.
        allowed = (
            CAPTION_DECISIONS
            if kind == "caption"
            else DUPLICATE_DECISIONS
        )

        # Reject empty or invalid manual decisions.
        if decision not in allowed:
            raise ValueError(
                f"Invalid or missing decision: {identifier}"
            )

        # Combine the manual decision with the original references.
        result = {
            **original,
            "decision": decision,
            "notes": row["notes"].strip()
        }

        # Store caption and image duplicate decisions separately.
        if kind == "caption":
            caption_reviews.append(result)
        else:
            duplicate_reviews.append(result)

    return caption_reviews, duplicate_reviews


def summarize(rows, allowed):

    """Calculate counts and percentages for one review category."""

    counts = Counter(
        row["decision"] for row in rows
    )

    total = len(rows)

    return {
        "total": total,

        "counts": {
            name: counts[name]
            for name in allowed
        },

        "percentages": {
            name: round(100 * counts[name] / total, 2)
            if total else 0
            for name in allowed
        }
    }


def write_report(summary, path):

    """Generate a readable Markdown quality report."""

    lines = [
        "# Manual image-caption quality review",
        ""
    ]

    # Create a separate table for each review category.
    for category, values in summary.items():

        lines.extend([
            f"## {category.replace('_', ' ').capitalize()}",
            "",
            f"Reviewed cases: {values['total']}",
            "",
            "| Decision | Count | Percentage |",
            "|---|---:|---:|"
        ])

        for decision, count in values["counts"].items():

            percentage = values["percentages"][decision]

            lines.append(
                f"| {decision} | {count} | {percentage:.2f}% |"
            )

        lines.append("")

    # Record the main interpretation and limitations.
    lines.extend([
        "## Interpretation",
        "",
        "- Use the representative sample to assess observed semantic quality.",
        "- Targeted warnings are not representative of the whole dataset.",
        "- Uncertain does not mean incorrect.",
        "- Most captions were not manually reviewed.",
        "- Confirmed duplicates must not cross dataset splits.",
        "- No original Trusted Zone assets were modified or deleted."
    ])

    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


def main():

    logger = configure_logging("validate_pair_review")

    config = load_config()

    version = config["dataset_version"]

    s3 = get_minio_client()

    # Load and verify the original candidate manifest.
    candidate, candidate_key, candidate_hash = (
        load_candidate_manifest(s3, config)
    )

    # Load and verify the original review plan.
    plan, plan_key, plan_hash = load_review_plan(
        s3,
        config,
        candidate,
        candidate_key,
        candidate_hash
    )

    # Locate the completed manual review file.
    directory = (
        PROJECT_DIR
        / "quality_reports"
        / version
        / "training_data"
        / "manual_review"
    )

    raw = (directory / "review_decisions.csv").read_bytes()

    # Read and validate all manual decisions.
    decisions = read_decisions(raw, logger)

    captions, duplicates = validate_decisions(
        plan,
        plan_hash,
        decisions
    )

    # Separate randomly selected captions from targeted warnings.
    representative = [
        row for row in captions
        if "representative_sample" in row["reasons"]
    ]

    targeted_only = [
        row for row in captions
        if "representative_sample" not in row["reasons"]
    ]

    # Calculate quality statistics for each group.
    summary = {
        "representative_sample": summarize(
            representative,
            CAPTION_DECISIONS
        ),

        "targeted_only": summarize(
            targeted_only,
            CAPTION_DECISIONS
        ),

        "all_caption_reviews": summarize(
            captions,
            CAPTION_DECISIONS
        ),

        "near_duplicate_reviews": summarize(
            duplicates,
            DUPLICATE_DECISIONS
        )
    }

    # Calculate additional statistics for each warning category.
    # These categories may overlap.
    for reason in REASONS[1:]:

        summary[reason] = summarize(
            [
                row for row in captions
                if reason in row["reasons"]
            ],
            CAPTION_DECISIONS
        )

    # Create the final manual review results manifest.
    # Preserve the decisions and their connection to the source data.
    result = {
        "dataset_version": version,

        "schema_version": 1,

        "artifact_type": "manual_pair_review_results",

        "source_plan": {
            "bucket": TRAINING_BUCKET,
            "key": plan_key,
            "sha256": plan_hash
        },

        "source_candidate": plan["source_candidate"],

        "source_screening": plan["source_screening"],

        "review_csv_sha256": sha256(raw),

        "review_method": "manual_visual_review",

        "candidate_caption_pairs": candidate["caption_pairs"],

        "summary": summary,

        "caption_reviews": captions,

        "duplicate_reviews": duplicates
    }

    # Save the review results permanently in MinIO.
    # Original Trusted Zone assets are not modified.
    key = manifest_key(
        version,
        "pair_review_results.json"
    )

    already_exists, checksum = save_manifest(
        s3,
        key,
        result
    )

    # Generate the local Markdown quality report.
    report = directory / "manual_review_summary.md"

    write_report(summary, report)

    # Display the results and record them in the log file.
    for category, values in summary.items():

        logger.info(
            "%s: %s",
            category,
            values["counts"]
        )

    logger.info(
        "Caption reviews validated: %d",
        len(captions)
    )

    logger.info(
        "Near-duplicate reviews validated: %d",
        len(duplicates)
    )

    logger.info(
        "Manifest status: %s",
        "Already exists (verified)"
        if already_exists else "Created"
    )

    logger.info(
        "Manifest SHA-256: %s",
        checksum
    )

    logger.info("Report: %s", report)


if __name__ == "__main__":
    main()