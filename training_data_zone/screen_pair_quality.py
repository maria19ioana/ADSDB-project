"""Screen candidate pairs for possible duplicate images and captions."""

import csv
from collections import defaultdict
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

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


# A 64-bit difference hash is compared using Hamming distance.
# These thresholds generate warnings, not automatic exclusions.
MAX_HASH_DISTANCE = 4
MIN_WORDS_WARNING = 3


def difference_hash(image):
    """Represent horizontal brightness changes using 64 bits."""

    # Convert a temporary copy to grayscale.
    # A 9 by 8 image gives 8 horizontal comparisons per row.
    small = image.convert("L").resize(
        (9, 8),
        Image.Resampling.LANCZOS
    )

    # Represent the pixels as a numerical array.
    pixels = np.asarray(small)

    # Compare each pixel with the pixel to its right.
    # True indicates an increase in brightness.
    bits = (
        pixels[:, 1:] > pixels[:, :-1]
    ).flatten()

    # Convert the 64 Boolean values into a single integer.
    value = 0

    for bit in bits:

        value = (value << 1) | int(bit)

    return value


def get_image_hashes(s3, candidate, logger):
    """Calculate perceptual hashes for all candidate images."""

    hashes = []

    # Sort the image groups for reproducible processing.
    groups = sorted(
        candidate["records"],
        key=lambda row: row["pair_id"]
    )

    for position, group in enumerate(groups, 1):

        # Read the actual image from the Trusted Zone.
        raw, response = read_object(
            s3,
            TRUSTED_BUCKET,
            group["image_key"]
        )

        metadata = response.get("Metadata", {})

        # Verify the image against its candidate manifest reference.
        if (
            sha256(raw) != group["image_sha256"]
            or metadata.get("sha256") != group["image_sha256"]
            or metadata.get("pair-id") != group["pair_id"]
            or metadata.get("dataset-version") != candidate["dataset_version"]
        ):

            raise ValueError(
                f"Trusted image changed: {group['image_key']}"
            )

        # Calculate hashes from the original orientation and
        # a temporary horizontally flipped version of the image.
        with Image.open(BytesIO(raw)) as image:

            image.load()

            normal_hash = difference_hash(image)

            flipped_hash = difference_hash(
                ImageOps.mirror(image)
            )

        # Store hexadecimal representations of the hashes.
        hashes.append({

            "pair_id": group["pair_id"],
            "species": group["species"],
            "image_key": group["image_key"],
            "dhash": f"{normal_hash:016x}",
            "flipped_dhash": f"{flipped_hash:016x}"

        })

        if position % 100 == 0 or position == len(groups):

            logger.info(
                "Hashed %d/%d candidate images",
                position,
                len(groups)
            )

    return hashes


def find_near_duplicates(hashes):
    """Flag image pairs with identical or nearby perceptual hashes."""

    candidates = []

    # Convert hexadecimal values back to integers once.
    values = [

        (
            int(row["dhash"], 16),
            int(row["flipped_dhash"], 16)
        )

        for row in hashes
    ]

    # Compare every image with every other image exactly once.
    # Include comparisons between different species.
    for i, left in enumerate(hashes):

        a, a_flip = values[i]

        for j in range(i + 1, len(hashes)):

            right = hashes[j]

            b, b_flip = values[j]

            # XOR identifies the differing bits.
            # bit_count counts the number of differences.
            direct = (a ^ b).bit_count()

            # Also check if one image could be a horizontally
            # flipped version of another image.
            mirrored = min(
                (a ^ b_flip).bit_count(),
                (a_flip ^ b).bit_count()
            )

            # Use the smallest observed Hamming distance.
            distance = min(direct, mirrored)

            # Flag potential near-duplicates.
            # Do not automatically delete them.
            if distance <= MAX_HASH_DISTANCE:

                candidates.append({

                    "left_pair_id": left["pair_id"],
                    "right_pair_id": right["pair_id"],

                    "left_species": left["species"],
                    "right_species": right["species"],

                    "left_image_key": left["image_key"],
                    "right_image_key": right["image_key"],

                    "hamming_distance": distance,

                    "mirrored_match": mirrored < direct,

                    "different_species": (
                        left["species"] != right["species"]
                    )

                })

    return candidates


def find_caption_warnings(candidate):
    """Locate short captions and repeated text across different images."""

    occurrences = defaultdict(list)

    short_captions = []

    # Process every candidate image-caption combination.
    for group in candidate["records"]:

        for record in group["captions"]:

            caption = record["caption"]

            reference = {

                "pair_id": group["pair_id"],
                "species": group["species"],

                "caption_id": record["caption_id"],
                "caption_index": record["caption_index"]

            }

            # Locate the individual short captions that need inspection.
            words = len(caption.split())

            if words < MIN_WORDS_WARNING:

                short_captions.append({

                    **reference,

                    "caption": caption,
                    "word_count": words

                })

            # Group captions according to their exact wording.
            # Do not alter capitalization, punctuation or meaning.
            occurrences[caption].append(reference)

    repeated = []

    # Identify descriptions associated with multiple distinct images.
    for caption, records in sorted(occurrences.items()):

        image_ids = {

            row["pair_id"]
            for row in records

        }

        if len(image_ids) > 1:

            repeated.append({

                "caption": caption,
                "image_count": len(image_ids),
                "occurrences": records

            })

    return short_captions, repeated


def write_csv(path, rows, fields):
    """Save a readable CSV even when no warnings were detected."""

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


def save_review_tables(screening, version):
    """Export the screening candidates for inspection and reporting."""

    report_dir = (
        PROJECT_DIR
        / "quality_reports"
        / version
        / "training_data"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the possible near-duplicate image combinations.
    write_csv(

        report_dir / "near_duplicate_candidates.csv",

        screening["near_duplicate_candidates"],

        [
            "left_pair_id",
            "right_pair_id",
            "left_species",
            "right_species",
            "left_image_key",
            "right_image_key",
            "hamming_distance",
            "mirrored_match",
            "different_species"
        ]

    )

    # Save the individual short captions.
    write_csv(

        report_dir / "short_captions.csv",

        screening["short_captions"],

        [
            "pair_id",
            "species",
            "caption_id",
            "caption_index",
            "caption",
            "word_count"
        ]

    )

    repeated_rows = []

    # Store every occurrence of repeated descriptions
    # without losing the original image identity.
    for group in screening["repeated_captions"]:

        for occurrence in group["occurrences"]:

            repeated_rows.append({

                **occurrence,

                "caption": group["caption"],

                "images_with_same_caption": group["image_count"]

            })

    write_csv(

        report_dir / "repeated_captions.csv",

        repeated_rows,

        [
            "pair_id",
            "species",
            "caption_id",
            "caption_index",
            "caption",
            "images_with_same_caption"
        ]

    )

    return report_dir


def main():

    # Configure logging and read the shared dataset settings.
    logger = configure_logging("screen_pair_quality")

    config = load_config()

    # Reuse the centralized MinIO connection.
    s3 = get_minio_client()

    try:

        # Load the verified candidate manifest from the Training Data Zone.
        candidate, source_key, source_hash = load_candidate_manifest(
            s3,
            config
        )

        logger.info(

            "Screening %d image groups and %d caption pairs",

            candidate["image_groups"],
            candidate["caption_pairs"]

        )

        # Calculate perceptual hashes for the images.
        hashes = get_image_hashes(
            s3,
            candidate,
            logger
        )

        # Identify potential near-duplicate images.
        near_duplicates = find_near_duplicates(
            hashes
        )

        # Identify quality warnings in the individual captions.
        short, repeated = find_caption_warnings(
            candidate
        )

        # Count unique images involved in possible near-duplicates.
        near_images = {

            edge[field]

            for edge in near_duplicates

            for field in (
                "left_pair_id",
                "right_pair_id"
            )

        }

        # Count the image groups containing short captions.
        short_groups = {

            row["pair_id"]

            for row in short

        }

        # Create a separate manifest containing the screening results.
        screening = {

            "dataset_version": config["dataset_version"],
            "schema_version": 1,

            "artifact_type": "pair_quality_screening",

            # Preserve the connection to the candidate dataset.
            "source_manifest": {

                "bucket": TRAINING_BUCKET,
                "key": source_key,
                "sha256": source_hash

            },

            # Record the method and parameters for reproducibility.
            "policy": {

                "hash_method": "dhash_grayscale_9x8_lanczos",

                "max_hamming_distance": MAX_HASH_DISTANCE,

                "horizontal_mirror_comparison": True,

                "short_caption_words": MIN_WORDS_WARNING,

                "caption_comparison": "exact_case_sensitive",

                "action": "flag_only"

            },

            # Structural screening does not verify semantic alignment.
            "semantic_quality_status": "not_yet_manually_verified",

            # Record the overall screening statistics.
            "summary": {

                "image_groups_screened": candidate["image_groups"],

                "caption_pairs_screened": candidate["caption_pairs"],

                "near_duplicate_candidates": len(near_duplicates),

                "images_in_near_duplicate_candidates": len(near_images),

                "cross_species_candidates": sum(

                    row["different_species"]

                    for row in near_duplicates

                ),

                "short_captions": len(short),

                "images_with_short_captions": len(short_groups),

                "repeated_caption_groups": len(repeated),

                "repeated_caption_occurrences": sum(

                    len(row["occurrences"])

                    for row in repeated

                )

            },

            # Store the individual screening results.
            "image_hashes": hashes,

            "near_duplicate_candidates": near_duplicates,

            "short_captions": short,

            "repeated_captions": repeated

        }

        # Save a separate versioned manifest without changing
        # the original candidate dataset.
        key = manifest_key(

            config["dataset_version"],

            "pair_quality_screening.json"

        )

        skipped, checksum = save_manifest(

            s3,

            key,

            screening

        )

        # Generate the local CSV reports for inspection.
        report_dir = save_review_tables(

            screening,

            config["dataset_version"]

        )

        # Display the final screening statistics.
        for name, count in screening["summary"].items():

            logger.info(
                "%s: %d",
                name,
                count
            )

        logger.info(

            "Manifest status: %s",

            "Already exists (verified)"
            if skipped
            else "Created"

        )

        logger.info(
            "Manifest: %s/%s",
            TRAINING_BUCKET,
            key
        )

        logger.info(
            "Manifest SHA-256: %s",
            checksum
        )

        logger.info(
            "Review tables: %s",
            report_dir
        )

        logger.info(
            "No candidate data was removed."
        )

    except Exception:

        logger.exception(
            "Pair quality screening failed"
        )

        raise


if __name__ == "__main__":

    main()