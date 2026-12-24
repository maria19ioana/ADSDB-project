"""Prepare a reproducible manual review of image-caption quality."""

import csv
import json
import random
from collections import defaultdict
from html import escape

from training_data_zone.training_data_zone import (
    PROJECT_DIR,
    TRUSTED_BUCKET,
    TRAINING_BUCKET,
    get_minio_client,
    load_config,
    configure_logging,
    read_object,
    sha256,
    manifest_key,
    load_candidate_manifest,
    save_manifest
)

IMAGES_PER_SPECIES = 2
CAPTIONS_PER_IMAGE = 2
REPEATED_GROUPS = 5


def load_screening(s3, version, candidate, candidate_key, candidate_hash):
    """Check that the screening belongs to this exact candidate manifest."""

    key = manifest_key(version, "pair_quality_screening.json")

    raw, response = read_object(s3, TRAINING_BUCKET, key)

    checksum = sha256(raw)
    screening = json.loads(raw)

    # Verify the screening results and their connection to the candidates.
    if (
        response.get("Metadata", {}).get("sha256") != checksum
        or screening["dataset_version"] != version
        or screening["schema_version"] != 1
        or screening["artifact_type"] != "pair_quality_screening"
        or screening["source_manifest"] != {
            "bucket": TRAINING_BUCKET,
            "key": candidate_key,
            "sha256": candidate_hash
        }
        or screening["summary"]["image_groups_screened"]
        != candidate["image_groups"]
        or screening["summary"]["caption_pairs_screened"]
        != candidate["caption_pairs"]
    ):
        raise ValueError(
            "Screening manifest does not match the candidate data"
        )

    return screening, key, checksum


def select_reviews(candidate, screening, seed):
    """Select representative cases and targeted quality warnings."""

    # Use the configured seed to reproduce the same selection.
    rng = random.Random(seed)

    by_species = defaultdict(list)
    captions = {}
    selected = defaultdict(set)

    # Index the original image groups and individual captions.
    for group in sorted(
        candidate["records"],
        key=lambda x: x["pair_id"]
    ):
        by_species[group["species"]].append(group)

        for caption in group["captions"]:
            captions[caption["caption_id"]] = {
                "pair_id": group["pair_id"],
                "species": group["species"],
                **caption
            }

    # Randomly select two images per species.
    for species in sorted(by_species):

        groups = by_species[species]

        sampled_groups = rng.sample(
            groups,
            min(IMAGES_PER_SPECIES, len(groups))
        )

        for group in sampled_groups:

            records = group["captions"]

            # Randomly select two captions for each sampled image.
            sampled_captions = rng.sample(
                records,
                min(CAPTIONS_PER_IMAGE, len(records))
            )

            for cap in sampled_captions:
                selected[cap["caption_id"]].add(
                    "representative_sample"
                )

    # Include every short caption reported during screening.
    for row in screening["short_captions"]:
        selected[row["caption_id"]].add("short_caption")

    # Inspect all captions for Unicode replacement characters.
    # These characters can indicate corrupted text.
    for caption_id, row in captions.items():

        if "\ufffd" in row["caption"]:
            selected[caption_id].add("encoding_warning")

    # Select the five most frequently repeated descriptions.
    repeated = sorted(
        screening["repeated_captions"],
        key=lambda x: (-x["image_count"], x["caption"])
    )[:REPEATED_GROUPS]

    # Review two occurrences of each selected repeated description.
    for group in repeated:

        rows = sorted(
            group["occurrences"],
            key=lambda x: x["pair_id"]
        )

        first = rows[0]

        # Prefer images from different species to examine ambiguity.
        second = next(
            (
                row for row in rows[1:]
                if row["species"] != first["species"]
            ),
            rows[1]
        )

        for row in (first, second):
            selected[row["caption_id"]].add(
                "repeated_caption"
            )

    # Sort the selected captions by image and caption position.
    ordered = sorted(
        selected,
        key=lambda cid: (
            captions[cid]["pair_id"],
            captions[cid]["caption_index"]
        )
    )

    # Each caption is reviewed only once, even if it has several warnings.
    caption_reviews = [
        {
            "review_id": f"C{i:03d}",
            **captions[cid],
            "reasons": sorted(selected[cid])
        }
        for i, cid in enumerate(ordered, 1)
    ]

    # Include every potential near-duplicate image pair.
    duplicate_reviews = [
        {
            "review_id": f"D{i:03d}",
            **edge
        }
        for i, edge in enumerate(
            screening["near_duplicate_candidates"], 1
        )
    ]

    return caption_reviews, duplicate_reviews


def export_review(s3, candidate, plan, checksum, directory):
    """Export images, an HTML review page and a CSV decision table."""

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "images").mkdir(exist_ok=True)

    groups = {
        group["pair_id"]: group
        for group in candidate["records"]
    }

    # Identify the images required for the manual review.
    needed = {
        row["pair_id"]
        for row in plan["caption_reviews"]
    }

    # Also include both images of each potential duplicate pair.
    for row in plan["duplicate_reviews"]:
        needed.update((
            row["left_pair_id"],
            row["right_pair_id"]
        ))

    images = {}

    # Download only the images needed for the review.
    for pair_id in sorted(needed):

        group = groups[pair_id]

        raw, response = read_object(
            s3,
            TRUSTED_BUCKET,
            group["image_key"]
        )

        # Verify that the image has not changed since candidate creation.
        if (
            sha256(raw) != group["image_sha256"]
            or response.get("Metadata", {}).get("sha256")
            != group["image_sha256"]
        ):
            raise ValueError(f"Trusted image changed: {pair_id}")

        # Generate a stable local filename for the image.
        filename = sha256(pair_id.encode("utf-8")) + ".jpg"

        # Preserve the original image bytes without resizing or cleaning.
        (directory / "images" / filename).write_bytes(raw)

        images[pair_id] = "images/" + filename

    # Group captions by image to display each photograph only once.
    by_image = defaultdict(list)

    for row in plan["caption_reviews"]:
        by_image[row["pair_id"]].append(row)

    # Create a simple HTML page for the visual inspection.
    page = ["""<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Image-caption quality review</title>
<style>
body {
    font: 16px Arial;
    max-width: 1000px;
    margin: 30px auto;
    padding: 15px;
}
section {
    border-top: 1px solid #bbb;
    padding: 20px 0;
}
img {
    max-width: 350px;
    max-height: 350px;
    object-fit: contain;
}
small {
    color: #555;
}
li {
    margin: 12px 0;
}
</style>

<h1>Image-caption quality review</h1>

<p>Record decisions in review_decisions.csv using each review ID.</p>

<h2>Caption reviews</h2>

<p>Use match, mismatch, unusable or uncertain.</p>
"""]

    # Display each photograph with its selected captions.
    for pair_id, rows in by_image.items():

        page.append(
            f'<section><h3>{escape(pair_id)}</h3>'
            f'<img src="{images[pair_id]}" alt="Bird photograph"><ul>'
        )

        for row in rows:

            page.append(
                f'<li><b>{row["review_id"]}</b>: '
                f'{escape(row["caption"])}<br>'
                f'<small>{escape(", ".join(row["reasons"]))}</small></li>'
            )

        page.append("</ul></section>")

    page.append(
        "<h2>Near-duplicate image reviews</h2>"
        "<p>Use duplicate, distinct or uncertain.</p>"
    )

    # Display potential near duplicates side by side.
    for row in plan["duplicate_reviews"]:

        left = row["left_pair_id"]
        right = row["right_pair_id"]

        page.append(
            f'<section><h3>{row["review_id"]}</h3>'
            f'<p>{escape(left)} | {escape(right)}</p>'
            f'<img src="{images[left]}" alt="First image"> '
            f'<img src="{images[right]}" alt="Second image"></section>'
        )

    page.append("</html>")

    # Save the HTML page containing the photographs and captions.
    (directory / "review.html").write_text(
        "\n".join(page),
        encoding="utf-8"
    )

    # Create the decision table for the manual review.
    rows = []

    for row in plan["caption_reviews"]:

        rows.append({
            "review_id": row["review_id"],
            "decision": "",
            "notes": "",
            "review_type": "caption",
            "species": row["species"],
            "reasons": "; ".join(row["reasons"]),
            "plan_sha256": checksum
        })

    # Add the image duplicate review cases to the same decision table.
    for row in plan["duplicate_reviews"]:

        rows.append({
            "review_id": row["review_id"],
            "decision": "",
            "notes": "",
            "review_type": "near_duplicate",
            "species": (
                row["left_species"] + " / " + row["right_species"]
            ),
            "reasons": "perceptual_hash_warning",
            "plan_sha256": checksum
        })

    path = directory / "review_decisions.csv"

    # Preserve existing manual decisions when the script is rerun.
    if path.exists():

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:
            reader = csv.DictReader(file)

            if reader.fieldnames == [f"Column{i}" for i in range(1, 8)]:
                reader = csv.DictReader(file)

            previous = list(reader)

        # Verify that existing decisions belong to this review plan.
        if (
            len(previous) != len(rows)
            or {r["review_id"] for r in previous}
            != {r["review_id"] for r in rows}
            or any(
                r["plan_sha256"] != checksum
                for r in previous
            )
        ):
            raise ValueError(
                "Existing decisions belong to a different review plan"
            )

    else:

        # UTF-8 with BOM improves compatibility with Excel.
        with path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "review_id",
                    "decision",
                    "notes",
                    "review_type",
                    "species",
                    "reasons",
                    "plan_sha256"
                ]
            )

            writer.writeheader()
            writer.writerows(rows)

    return len(needed)


def main():

    logger = configure_logging("prepare_pair_review")

    config = load_config()
    version = config["dataset_version"]

    s3 = get_minio_client()

    # Load the verified candidate manifest from the Training Data Zone.
    candidate, candidate_key, candidate_hash = (
        load_candidate_manifest(s3, config)
    )

    # Load and verify the screening results.
    screening, screening_key, screening_hash = load_screening(
        s3,
        version,
        candidate,
        candidate_key,
        candidate_hash
    )

    # Select the representative sample and targeted review cases.
    captions, duplicates = select_reviews(
        candidate,
        screening,
        config["random_seed"]
    )

    # Count the cases selected for each reason.
    counts = {
        reason: sum(
            reason in row["reasons"]
            for row in captions
        )
        for reason in (
            "representative_sample",
            "short_caption",
            "encoding_warning",
            "repeated_caption"
        )
    }

    # Store selection rules and parent references for reproducibility.
    plan = {
        "dataset_version": version,
        "schema_version": 1,
        "artifact_type": "manual_pair_review_plan",

        "source_candidate": {
            "bucket": TRAINING_BUCKET,
            "key": candidate_key,
            "sha256": candidate_hash
        },

        "source_screening": {
            "bucket": TRAINING_BUCKET,
            "key": screening_key,
            "sha256": screening_hash
        },

        "policy": {
            "random_seed": config["random_seed"],
            "images_per_species": IMAGES_PER_SPECIES,
            "captions_per_image": CAPTIONS_PER_IMAGE,
            "repeated_groups": REPEATED_GROUPS,
            "encoding_warning": "Unicode U+FFFD"
        },

        "selection_counts": counts,
        "caption_reviews": captions,
        "duplicate_reviews": duplicates
    }

    # Save the review plan in MinIO without overwriting existing artifacts.
    key = manifest_key(version, "pair_review_plan.json")

    already_exists, checksum = save_manifest(
        s3,
        key,
        plan
    )

    # Prepare the local review package.
    directory = (
        PROJECT_DIR
        / "quality_reports"
        / version
        / "training_data"
        / "manual_review"
    )

    images = export_review(
        s3,
        candidate,
        plan,
        checksum,
        directory
    )

    # Report the results of the review selection.
    for name, count in counts.items():
        logger.info("%s: %d", name, count)

    logger.info("Unique caption reviews: %d", len(captions))
    logger.info("Near-duplicate reviews: %d", len(duplicates))
    logger.info("Images downloaded: %d", images)

    logger.info(
        "Manifest status: %s",
        "Already exists (verified)" if already_exists else "Created"
    )

    logger.info("Review plan SHA-256: %s", checksum)
    logger.info("Open review.html in: %s", directory)


if __name__ == "__main__":
    main()