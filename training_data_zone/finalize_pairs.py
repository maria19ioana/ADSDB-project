"""Combine the quality checks into a versioned eligible-pair manifest."""

import csv
import json
from collections import Counter

from training_data_zone.training_data_zone import (
    PROJECT_DIR, TRAINING_BUCKET, get_minio_client,
    configure_logging, load_config, load_candidate_manifest,
    manifest_key, read_object, sha256, save_manifest
)
from training_data_zone.validate_pair_review import (
    load_review_plan, CAPTION_DECISIONS, DUPLICATE_DECISIONS
)


def load_verified(s3, version, filename, artifact_type):
    """Read an existing manifest and validate its integrity."""
    key = manifest_key(version, filename)
    raw, response = read_object(s3, TRAINING_BUCKET, key)
    checksum = sha256(raw)
    metadata = response.get("Metadata", {})
    data = json.loads(raw)

    if (
        metadata.get("sha256") != checksum
        or metadata.get("dataset-version") != version
        or response.get("ContentType") != "application/json"
        or data["dataset_version"] != version
        or data["schema_version"] != 1
        or data["artifact_type"] != artifact_type
    ):
        raise ValueError(f"Invalid manifest: {filename}")

    return data, {"bucket": TRAINING_BUCKET, "key": key, "sha256": checksum}


def validate_reviews(plan, review):
    """Check that the completed reviews still match the original plan."""
    for category, allowed in (
        ("caption_reviews", CAPTION_DECISIONS),
        ("duplicate_reviews", DUPLICATE_DECISIONS)
    ):
        original = plan[category]
        completed = review[category]

        # Decisions and notes are the only fields the reviewer can add.
        if len(original) != len(completed):
            raise ValueError(f"Incomplete reviews: {category}")

        for expected, row in zip(original, completed):
            actual = {
                k: v for k, v in row.items()
                if k not in ("decision", "notes")
            }
            if actual != expected or row["decision"] not in allowed:
                raise ValueError(f"Invalid review: {row['review_id']}")

    return {
        row["caption_id"]: row["decision"]
        for row in review["caption_reviews"]
    }


def validate_tokens(candidate, audit):
    """Verify that every candidate caption has a valid tokenizer result."""
    settings = json.loads(
        (PROJECT_DIR / "model_config.json").read_text(encoding="utf-8")
    )

    info = audit["tokenizer"]
    limit = settings["context_length"]
    special = info["special_tokens"]

    if (
        info["configuration"] != settings
        or info["context_length"] != limit
        or special != 2
        or info["maximum_content_tokens"] != limit - special
        or audit["policy"]["truncation"] is not False
        or audit["policy"]["padding"] is not False
        or audit["policy"]["add_special_tokens"] is not True
    ):
        raise ValueError("Tokenizer audit does not match model configuration")

    expected = {
        caption["caption_id"]: (group["pair_id"], group["species"])
        for group in candidate["records"]
        for caption in group["captions"]
    }
    indexed = {}

    for row in audit["records"]:
        cid = row["caption_id"]
        length = row["token_count"]

        if cid in indexed or expected.get(cid) != (
            row["pair_id"], row["species"]
        ):
            raise ValueError(f"Unexpected or duplicate caption: {cid}")

        if type(length) is not int or length < special:
            raise ValueError(f"Invalid token length: {cid}")

        status = (
            "empty_after_tokenization" if length == special
            else "over_limit" if length > limit
            else "compatible"
        )

        if (
            row["status"] != status
            or row["content_token_count"] != length - special
            or row["excess_tokens"] != max(0, length - limit)
        ):
            raise ValueError(f"Inconsistent tokenizer result: {cid}")

        indexed[cid] = row

    if indexed.keys() != expected.keys():
        raise ValueError("Tokenizer audit does not cover every candidate")

    return indexed


def finalize(candidate, decisions, tokens, review):
    """Exclude known invalid captions while preserving image groups."""
    groups = []
    excluded = []
    empty_groups = []
    retained_reviews = Counter()

    for group in candidate["records"]:
        accepted = []

        for caption in group["captions"]:
            cid = caption["caption_id"]
            decision = decisions.get(cid, "not_reviewed")
            token = tokens[cid]

            # A caption can fail more than one quality check.
            reasons = []
            if decision in ("mismatch", "unusable"):
                reasons.append(decision)
            if token["status"] != "compatible":
                reasons.append(token["status"])

            item = {
                **caption,
                "semantic_review_status": decision,
                "token_count": token["token_count"]
            }

            if reasons:
                excluded.append({
                    **item,
                    "pair_id": group["pair_id"],
                    "species": group["species"],
                    "reasons": reasons
                })
            else:
                # Uncertain and unreviewed captions are not claimed as verified.
                accepted.append(item)
                retained_reviews[decision] += 1

        # An image without any eligible caption cannot be used for CLIP.
        if accepted:
            groups.append({
                **group, "captions": accepted,
                "caption_count": len(accepted)
            })
        else:
            empty_groups.append(group["pair_id"])

    # Preserve all duplicate links, including links through excluded groups.
    # The split step will group connected images before assigning subsets.
    constraints = [
        row for row in review["duplicate_reviews"]
        if row["decision"] in ("duplicate", "uncertain")
    ]

    eligible_count = sum(group["caption_count"] for group in groups)
    if eligible_count + len(excluded) != candidate["caption_pairs"]:
        raise ValueError("Caption counts do not balance")

    summary = {
        "candidate_image_groups": candidate["image_groups"],
        "eligible_image_groups": len(groups),
        "excluded_image_groups": len(empty_groups),
        "candidate_caption_pairs": candidate["caption_pairs"],
        "eligible_caption_pairs": eligible_count,
        "excluded_caption_pairs": len(excluded),
        "retention_percentage": round(
            100 * eligible_count / candidate["caption_pairs"], 2
        ),
        "exclusion_reasons": dict(Counter(
            reason for row in excluded for reason in row["reasons"]
        )),
        "retained_review_status": dict(retained_reviews),
        "duplicate_constraints": len(constraints)
    }

    return groups, excluded, empty_groups, constraints, summary


def export_reports(candidate, manifest, directory):
    """Compare coverage before and after the analytical quality checks."""
    directory.mkdir(parents=True, exist_ok=True)

    def coverage(groups):
        images = Counter(group["species"] for group in groups)
        captions = Counter()
        for group in groups:
            captions[group["species"]] += group["caption_count"]
        return images, captions

    before_i, before_c = coverage(candidate["records"])
    after_i, after_c = coverage(manifest["records"])

    with (directory / "eligible_species_coverage.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "species", "images_before", "images_after",
            "captions_before", "captions_after"
        ])
        for species in sorted(before_i):
            writer.writerow([
                species, before_i[species], after_i[species],
                before_c[species], after_c[species]
            ])

    with (directory / "excluded_captions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        fields = [
            "pair_id", "species", "caption_id", "caption_index",
            "caption", "semantic_review_status", "token_count", "reasons"
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in manifest["excluded_captions"]:
            writer.writerow({**row, "reasons": "; ".join(row["reasons"])})

    lines = ["# Final pair quality summary", ""]
    for name, value in manifest["summary"].items():
        lines.append(f"- **{name}**: {value}")

    lines.extend([
        "", "## Interpretation", "",
        "- Exclusion reasons can overlap; each excluded caption is counted once.",
        "- Known mismatches, unusable and tokenizer-incompatible captions are excluded.",
        "- Uncertain and unreviewed captions remain eligible, not semantically verified.",
        "- Repeated wording is retained because it may correctly describe several images.",
        "- Duplicate constraints must be respected when creating dataset splits.",
        "- No original Trusted Zone files are modified."
    ])
    (directory / "final_pair_quality_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    logger = configure_logging("finalize_pairs")
    config = load_config()
    version = config["dataset_version"]
    s3 = get_minio_client()

    # Start from the verified original candidate manifest.
    candidate, key, checksum = load_candidate_manifest(s3, config)
    source = {"bucket": TRAINING_BUCKET, "key": key, "sha256": checksum}

    plan, plan_key, plan_hash = load_review_plan(
        s3, config, candidate, key, checksum
    )
    review, review_ref = load_verified(
        s3, version, "pair_review_results.json", "manual_pair_review_results"
    )
    audit, audit_ref = load_verified(
        s3, version, "tokenizer_compatibility.json", "tokenizer_compatibility"
    )

    # Both quality checks must refer to exactly the same dataset.
    if (
        review["source_candidate"] != source
        or audit["source_candidate"] != source
        or review["source_plan"] != {
            "bucket": TRAINING_BUCKET, "key": plan_key, "sha256": plan_hash
        }
        or review["source_screening"] != plan["source_screening"]
        or review["candidate_caption_pairs"] != candidate["caption_pairs"]
    ):
        raise ValueError("Quality manifest lineage mismatch")

    decisions = validate_reviews(plan, review)
    tokens = validate_tokens(candidate, audit)

    groups, excluded, empty, constraints, summary = finalize(
        candidate, decisions, tokens, review
    )

    # Record the selection policy and its complete lineage.
    manifest = {
        "dataset_version": version,
        "schema_version": 1,
        "artifact_type": "eligible_image_caption_pairs",
        "source_bucket": candidate["source_bucket"],
        "source_candidate": source,
        "source_review_results": review_ref,
        "source_tokenizer_results": audit_ref,
        "model_configuration": audit["tokenizer"]["configuration"],
        "policy": {
            "excluded_review_status": ["mismatch", "unusable"],
            "required_tokenizer_status": "compatible",
            "retain_uncertain_and_unreviewed": True,
            "retain_repeated_captions": True,
            "group_duplicate_or_uncertain_images": True
        },
        "summary": summary,
        "records": groups,
        "excluded_captions": excluded,
        "excluded_image_groups": empty,
        "duplicate_constraints": constraints
    }

    output_key = manifest_key(version, "eligible_pairs.json")
    already_exists, digest = save_manifest(s3, output_key, manifest)

    directory = PROJECT_DIR / "quality_reports" / version / "training_data"
    export_reports(candidate, manifest, directory)

    for name, value in summary.items():
        logger.info("%s: %s", name, value)

    logger.info("Manifest status: %s",
                "Already exists (verified)" if already_exists else "Created")
    logger.info("Manifest: %s/%s", TRAINING_BUCKET, output_key)
    logger.info("Manifest SHA-256: %s", digest)


if __name__ == "__main__":
    main()
