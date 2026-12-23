"""Build candidate image-caption pairs from the Trusted Zone."""

from collections import Counter

from training_data_zone.training_data_zone import (
    get_minio_client,
    load_config,
    configure_logging,
    sha256,
    manifest_key,
    ensure_bucket,
    load_trusted_inputs,
    read_trusted_asset,
    save_manifest,
    TRUSTED_BUCKET,
    TRAINING_BUCKET
)


def extract_captions(raw, text_record):
    """Read individual captions from a trusted text file."""

    # Decode the already validated UTF-8 content.
    text = raw.decode("utf-8")

    # A final newline does not represent an extra caption.
    if text.endswith("\n"):
        text = text[:-1]

    # Every line corresponds to an individual description.
    captions = text.split("\n") if text else []

    # Confirm that the caption structure agrees with the
    # Trusted Zone quality metrics.
    if (
        not captions
        or any(not caption.strip() for caption in captions)
        or len(captions) != text_record["after"]["nonempty_lines"]
        or len(set(captions)) != len(captions)
    ):

        raise ValueError(
            f"Unexpected caption structure: "
            f"{text_record['pair_id']}"
        )

    records = []

    for position, caption in enumerate(captions, 1):

        # Generate a deterministic identifier for the specific
        # combination of the original image and the caption.
        identifier = sha256(
            (
                text_record["pair_id"]
                + "\0"
                + caption
            ).encode("utf-8")
        )

        # Preserve the original wording of the trusted caption.
        records.append({
            "caption_id": identifier,
            "caption_index": position,
            "caption": caption
        })

    return records


def build_candidates(s3, config, logger):
    """Match accepted images and captions by their original pair_id."""

    # Load and verify the completed source manifests.
    inputs, lineage, settings = load_trusted_inputs(
        s3,
        config
    )

    images = inputs["images"]
    texts = inputs["text"]

    groups = []
    excluded = []

    species_counts = Counter()
    caption_counts = Counter()

    # Sort identifiers to make the output reproducible.
    for position, pair_id in enumerate(sorted(images), 1):

        image = images[pair_id]
        text = texts[pair_id]

        species = image["species"]

        # Both modalities must have passed the Trusted Zone checks.
        if (
            image["status"] != "trusted"
            or text["status"] != "trusted"
        ):

            excluded.append({
                "pair_id": pair_id,
                "species": species,
                "image_status": image["status"],
                "text_status": text["status"],
                "image_reason": image["reason"],
                "text_reason": text["reason"]
            })

            continue

        # Verify the actual image bytes.
        # We do not store another copy of the image.
        read_trusted_asset(
            s3,
            image,
            config,
            lineage["images"]["quality_policy"],
            "image/jpeg"
        )

        # Read and verify the corresponding trusted text file.
        raw = read_trusted_asset(
            s3,
            text,
            config,
            lineage["text"]["quality_policy"],
            "text/plain; charset=utf-8"
        )

        # Extract the individual descriptions.
        captions = extract_captions(
            raw,
            text
        )

        # One group represents one original image
        # and all corresponding captions.
        groups.append({

            "pair_id": pair_id,
            "species": species,

            # Store the image reference and checksum.
            "image_key": image["trusted_key"],
            "image_sha256": image["trusted_sha256"],

            # Preserve the pixel hash for later duplicate checks.
            "pixel_hash": image["after"]["pixel_hash"],

            # Store the text reference and checksum.
            "text_key": text["trusted_key"],
            "text_sha256": text["trusted_sha256"],

            # Preserve any existing quality warnings.
            "image_flags": image["flags"],
            "text_flags": text["flags"],

            # Store all captions associated with the image.
            "caption_count": len(captions),
            "captions": captions
        })

        # Update the per-species statistics.
        species_counts[species] += 1
        caption_counts[species] += len(captions)

        if position % 100 == 0:

            logger.info(
                "Checked %d/%d original identifiers",
                position,
                len(images)
            )

    # Prevent the creation of an empty candidate dataset.
    if not groups:

        raise ValueError(
            "No complete image-text groups are available"
        )

    # Include every original species, even if none of its
    # assets passed the quality checks.
    all_species = sorted({
        row["species"]
        for row in images.values()
    })

    coverage = [

        {
            "species": species,
            "image_groups": species_counts[species],
            "caption_pairs": caption_counts[species]
        }

        for species in all_species
    ]

    # Prepare the completed candidate manifest.
    # There are no execution timestamps or random sampling,
    # so the same input produces the same output.
    return {

        "dataset_version": config["dataset_version"],
        "schema_version": 1,

        "artifact_type": "candidate_image_caption_pairs",

        # Semantic quality verification will be performed later.
        "semantic_quality_status": "not_yet_verified",

        # Information about the original data source.
        "source_bucket": TRUSTED_BUCKET,
        "source_selection": settings,
        "source_manifests": lineage,

        # Dataset statistics.
        "original_identifiers": len(images),
        "image_groups": len(groups),
        "caption_pairs": sum(caption_counts.values()),
        "excluded_identifiers": len(excluded),

        "species_coverage": coverage,

        # Record exclusions without removing original assets.
        "excluded": excluded,

        # Store all candidate image groups and their captions.
        "records": groups
    }


def main():

    # Configure logging and load the shared dataset configuration.
    logger = configure_logging("build_candidate_pairs")

    config = load_config()

    # Reuse the centralized MinIO connection.
    s3 = get_minio_client()

    try:

        # Create the Training Data Zone bucket if it does not exist.
        ensure_bucket(s3)

        # Construct the candidate image-caption dataset.
        manifest = build_candidates(
            s3,
            config,
            logger
        )

        # Construct the versioned manifest path.
        key = manifest_key(
            config["dataset_version"],
            "candidate_pairs.json"
        )

        # Publish the completed manifest only after
        # all candidate assets have been verified.
        skipped, checksum = save_manifest(
            s3,
            key,
            manifest
        )

        # Display the final dataset statistics.
        logger.info(
            "Original identifiers: %d",
            manifest["original_identifiers"]
        )

        logger.info(
            "Complete image groups: %d",
            manifest["image_groups"]
        )

        logger.info(
            "Individual caption pairs: %d",
            manifest["caption_pairs"]
        )

        logger.info(
            "Excluded identifiers: %d",
            manifest["excluded_identifiers"]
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

    except Exception:

        logger.exception(
            "Candidate pair construction failed"
        )

        raise


if __name__ == "__main__":

    main()