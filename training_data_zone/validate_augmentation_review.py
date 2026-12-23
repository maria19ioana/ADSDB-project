"""Validate the visual review and publish augmented-training eligibility."""

import csv
from collections import Counter
from io import StringIO

from training_data_zone.training_data_zone import (
    PROJECT_DIR, TRAINING_BUCKET, get_minio_client,
    configure_logging, load_config, manifest_key, sha256, save_manifest
)
from training_data_zone.finalize_pairs import load_verified
from training_data_zone.augment_training_data import load_augmentation_config
from training_data_zone.prepare_augmentation_review import (
    load_augmentation, select_cases, FLIP_SAMPLE,
    BRIGHTNESS_SAMPLE_PER_FACTOR, CLIPPING_SAMPLE_PER_FACTOR
)

COLUMNS = [
    "review_id", "decision", "notes", "transform", "reason",
    "species", "parent_pair_id", "augmented_pair_id", "plan_sha256"
]
DECISIONS = ("preserved", "changed", "uncertain")


def load_review_plan(s3, config, settings, augmented, source, split_ref):
    """Verify that the review plan matches its original reproducible selection."""
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]
    plan, ref = load_verified(
        s3, version, f"augmentation_review_plan_{aug_version}.json",
        "augmentation_visual_review_plan"
    )
    cases = select_cases(augmented, settings, config["random_seed"])
    expected_counts = dict(Counter(case["reason"] for case in cases))

    if (
        plan["augmentation_version"] != aug_version
        or plan["source_augmented"] != source
        or plan["source_splits"] != split_ref
        or plan["random_seed"] != config["random_seed"]
        or plan["sampling"] != {
            "random_flips": FLIP_SAMPLE,
            "random_brightness_per_factor": BRIGHTNESS_SAMPLE_PER_FACTOR,
            "targeted_clipping_per_factor": CLIPPING_SAMPLE_PER_FACTOR
        }
        or plan["selection_counts"] != expected_counts
        or plan["cases"] != cases
    ):
        raise ValueError("Review plan does not match the recorded augmentation")

    return plan, ref


def read_decisions(raw, logger):
    """Load the edited CSV, accepting the known optional Excel header."""
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(reader, [])

    # Excel may add generic column names above our original header.
    if header == [f"Column{i}" for i in range(1, len(COLUMNS) + 1)]:
        logger.info("Ignoring the extra Excel header")
        header = next(reader, [])

    if header != COLUMNS:
        raise ValueError("Unexpected review CSV header")

    decisions = {}
    for values in reader:
        if not values or not any(values):
            continue
        if len(values) != len(COLUMNS):
            raise ValueError("Incorrect number of CSV columns")
        row = dict(zip(COLUMNS, values))
        identifier = row["review_id"]
        if identifier in decisions:
            raise ValueError(f"Duplicated review ID: {identifier}")
        decisions[identifier] = row

    return decisions


def validate_decisions(plan, checksum, decisions):
    """Require one valid decision per case, with unchanged case metadata."""
    expected = {case["review_id"]: case for case in plan["cases"]}
    if decisions.keys() != expected.keys():
        raise ValueError(
            f"Missing reviews: {sorted(expected.keys() - decisions.keys())}; "
            f"Unexpected reviews: {sorted(decisions.keys() - expected.keys())}"
        )

    results = []
    fields = ("transform", "reason", "species", "parent_pair_id", "augmented_pair_id")
    for identifier, original in expected.items():
        row = decisions[identifier]

        # Reviewers may modify only the decision and notes columns.
        if (
            row["plan_sha256"] != checksum
            or any(row[field] != original[field] for field in fields)
        ):
            raise ValueError(f"Review metadata changed: {identifier}")

        decision = row["decision"].strip().lower()
        notes = row["notes"].strip()
        if decision not in DECISIONS:
            raise ValueError(f"Invalid or missing decision: {identifier}")
        if decision != "preserved" and not notes:
            raise ValueError(f"Explain changed or uncertain case: {identifier}")

        results.append({**original, "decision": decision, "notes": notes})

    return results


def summarize(rows):
    counts = Counter(row["decision"] for row in rows)
    return {
        "total": len(rows),
        "counts": {decision: counts[decision] for decision in DECISIONS},
        "percentages": {
            decision: round(100 * counts[decision] / len(rows), 2) if rows else 0
            for decision in DECISIONS
        }
    }


def select_eligible(augmented, reviews):
    """Exclude changed or uncertain derivatives, not their original parents."""
    reviewed = {row["augmented_pair_id"]: row for row in reviews}
    all_ids = {row["pair_id"] for row in augmented["records"]}
    if (
        len(reviewed) != len(reviews)
        or not reviewed.keys() <= all_ids
    ):
        raise ValueError("Unexpected or duplicate reviewed synthetic image")

    excluded = [
        {
            "pair_id": row["pair_id"], "review_id": reviewed[row["pair_id"]]["review_id"],
            "decision": reviewed[row["pair_id"]]["decision"],
            "caption_pairs": row["caption_count"]
        }
        for row in augmented["records"]
        if row["pair_id"] in reviewed
        and reviewed[row["pair_id"]]["decision"] in ("changed", "uncertain")
    ]
    excluded_ids = {row["pair_id"] for row in excluded}
    counts = Counter()
    retained_reviews = Counter()
    for row in augmented["records"]:
        if row["pair_id"] not in excluded_ids:
            counts[row["species"]] += 1
            status = reviewed[row["pair_id"]]["decision"] if row["pair_id"] in reviewed else "not_reviewed"
            retained_reviews[status] += 1

    removed_pairs = sum(row["caption_pairs"] for row in excluded)
    source_summary = augmented["summary"]
    approved_images = source_summary["generated_images"] - len(excluded)
    approved_pairs = source_summary["generated_caption_pairs"] - removed_pairs

    summary = {
        "reviewed_images": len(reviews),
        "reviewed_species": len({row["species"] for row in reviews}),
        "captions_displayed": sum(len(row["captions"]) for row in reviews),
        "review_coverage_percentage": round(100 * len(reviews) / source_summary["generated_images"], 2),
        "overall_review": summarize(reviews),
        "random_review": summarize([row for row in reviews if row["reason"].startswith("random_")]),
        "by_selection_reason": {
            reason: summarize([row for row in reviews if row["reason"] == reason])
            for reason in sorted({row["reason"] for row in reviews})
        },
        "by_transform": {
            transform: summarize([row for row in reviews if row["transform"] == transform])
            for transform in sorted({row["transform"] for row in reviews})
        },
        "retained_review_status": dict(retained_reviews),
        "eligible_augmented_images": approved_images,
        "eligible_augmented_caption_pairs": approved_pairs,
        "excluded_augmented_images": len(excluded),
        "excluded_augmented_caption_pairs": removed_pairs,
        "final_training_images": source_summary["original_training_images"] + approved_images,
        "final_training_caption_pairs": source_summary["original_training_caption_pairs"] + approved_pairs
    }
    if sum(counts.values()) != approved_images:
        raise ValueError("Final image counts do not balance")

    return excluded, summary


def export_report(manifest, directory):
    """Keep the random and targeted review findings separate in the report."""
    summary = manifest["summary"]
    lines = [
        "# Augmentation visual review results", "",
        f"Reviewed images: {summary['reviewed_images']}",
        f"Reviewed species: {summary['reviewed_species']}",
        f"Captions displayed: {summary['captions_displayed']}",
        f"Review coverage: {summary['review_coverage_percentage']}%", "",
        "| Sample | Preserved | Changed | Uncertain | Total |",
        "|---|---:|---:|---:|---:|"
    ]
    for name, result in summary["by_selection_reason"].items():
        c = result["counts"]
        lines.append(f"| {name} | {c['preserved']} | {c['changed']} | {c['uncertain']} | {result['total']} |")

    lines.extend(["", "## Final eligibility", ""])
    for name in (
        "eligible_augmented_images", "eligible_augmented_caption_pairs",
        "excluded_augmented_images", "excluded_augmented_caption_pairs",
        "final_training_images", "final_training_caption_pairs"
    ):
        lines.append(f"- **{name}**: {summary[name]}")
    lines.extend([
        "", "## Limitations", "",
        "- The audit examines newly introduced changes, not independent correctness of every caption.",
        "- Random per-transform samples and targeted clipping cases are not a simple random sample of all derivatives.",
        "- The review is a single-reviewer judgment and covers only a subset of generated images.",
        "- Unreviewed generated images remain eligible under automatic safeguards, not manually verified.",
        "- No original images, split assignments or generated objects are modified."
    ])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "augmentation_review_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    logger = configure_logging("validate_augmentation_review")
    config = load_config()
    settings = load_augmentation_config()
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]
    s3 = get_minio_client()

    augmented, source, split_ref = load_augmentation(s3, config, settings)
    plan, plan_ref = load_review_plan(s3, config, settings, augmented, source, split_ref)

    directory = (
        PROJECT_DIR / "quality_reports" / version / "training_data"
        / f"augmentation_{aug_version}" / "manual_review"
    )
    raw = (directory / "review_decisions.csv").read_bytes()
    decisions = read_decisions(raw, logger)
    reviews = validate_decisions(plan, plan_ref["sha256"], decisions)
    excluded, summary = select_eligible(augmented, reviews)

    # Reference the complete augmented dataset instead of duplicating its records.
    manifest = {
        "dataset_version": version, "schema_version": 1,
        "artifact_type": "augmentation_visual_review_results",
        "augmentation_version": aug_version,
        "source_augmented": source,
        "source_splits": split_ref,
        "source_review_plan": plan_ref,
        "review_csv_sha256": sha256(raw),
        "policy": {
            "excluded_review_decisions": ["changed", "uncertain"],
            "unreviewed": "eligible_under_automatic_safeguards"
        },
        "summary": summary,
        "excluded_augmented_pair_ids": [row["pair_id"] for row in excluded],
        "excluded_derivatives": excluded,
        "reviews": reviews
    }

    key = manifest_key(version, f"augmentation_review_results_{aug_version}.json")
    already_exists, digest = save_manifest(s3, key, manifest)
    export_report(manifest, directory)

    for name, result in summary["by_selection_reason"].items():
        logger.info("%s: %s", name, result["counts"])
    for name in (
        "reviewed_images", "captions_displayed", "review_coverage_percentage",
        "eligible_augmented_images", "eligible_augmented_caption_pairs",
        "excluded_augmented_images", "excluded_augmented_caption_pairs",
        "final_training_images", "final_training_caption_pairs"
    ):
        logger.info("%s: %s", name, summary[name])
    logger.info("Manifest status: %s",
                "Already exists (verified)" if already_exists else "Created")
    logger.info("Manifest: %s/%s", TRAINING_BUCKET, key)
    logger.info("Manifest SHA-256: %s", digest)
    logger.info("Report: %s", directory / "augmentation_review_summary.md")


if __name__ == "__main__":
    main()
