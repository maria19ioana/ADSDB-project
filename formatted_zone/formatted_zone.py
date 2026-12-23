"""Shared storage and lineage functions for Part 2 formatting."""

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path, PurePosixPath

from botocore.exceptions import ClientError
from minio_client import get_minio_client


# Locate the project configuration.
PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_FILE = PROJECT_DIR / "dataset_config.json"
LOG_DIR = PROJECT_DIR / "logs"

# Define the source and destination zones.
SOURCE_BUCKET = "landingzone"
TARGET_BUCKET = "formattedzone"

PERSISTENT_PREFIX = "persistent_landing/"
SOURCE = "huggingface_cub200"

LOGGER = logging.getLogger(__name__)


def read_object(s3, bucket, key):
    """Read an object and close its response stream."""

    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    body = response["Body"]

    try:
        return body.read(), response
    finally:
        body.close()


def head_if_exists(s3, bucket, key):
    """Check whether an object already exists."""

    try:
        return s3.head_object(
            Bucket=bucket,
            Key=key
        )

    except ClientError as error:

        # Return None only if the object is missing.
        if error.response["Error"]["Code"] in (
            "404", "NoSuchKey", "NotFound"
        ):
            return None

        # Do not hide connection or permission errors.
        raise


def target_key(source_key, extension):
    """Preserve the persistent path and standardize the extension."""

    if not source_key.startswith(PERSISTENT_PREFIX):
        raise ValueError(
            f"Invalid persistent key: {source_key}"
        )

    # Remove the Persistent Landing prefix.
    relative = source_key[len(PERSISTENT_PREFIX):]

    # Keep the species, version and filename.
    # Change only the file extension.
    return PurePosixPath(relative).with_suffix(
        extension
    ).as_posix()


def load_records(s3, config, modality, extension):
    """Read the Persistent Landing manifest for one modality."""

    version = config["dataset_version"]

    key = f"manifests/{SOURCE}/{version}/persistent.json"

    raw, _ = read_object(
        s3, SOURCE_BUCKET, key
    )

    manifest = json.loads(raw)

    # Calculate the expected number of files per modality.
    expected = (
        config["species_end"]
        - config["species_start"] + 1
    ) * config["images_per_species"]

    # Verify that the manifest matches the dataset version and size.
    if (
        manifest["dataset_version"] != version
        or manifest["total_objects"] != expected * 2
        or len(manifest["records"]) != expected * 2
    ):
        raise ValueError(
            "Persistent manifest does not match "
            "the dataset configuration"
        )

    # Verify that the completed transfer refers to the original selection.
    selection_key = (
        f"manifests/{SOURCE}/{version}/selection.json"
    )

    selection_raw, _ = read_object(
        s3, SOURCE_BUCKET, selection_key
    )

    selection = json.loads(selection_raw)

    fields = (
        "dataset_version",
        "hf_repo",
        "hf_revision",
        "species_start",
        "species_end",
        "images_per_species",
        "random_seed"
    )

    expected_config = {
        field: config[field] for field in fields
    }

    # Prevent silent changes to the previously selected dataset.
    if (
        manifest["source_selection_key"] != selection_key
        or manifest["source_selection_sha256"]
        != hashlib.sha256(selection_raw).hexdigest()
        or selection["configuration"] != expected_config
    ):
        raise ValueError(
            "Persistent transfer does not match "
            "the current selection"
        )

    # Process only the requested modality.
    records = [
        record for record in manifest["records"]
        if record["modality"] == modality
    ]

    # Check that all expected source identifiers are present.
    if (
        len(records) != expected
        or len({
            record["pair_id"] for record in records
        }) != expected
    ):
        raise ValueError(
            f"Unexpected number of {modality} records"
        )

    seen = set()

    for record in records:

        metadata = record["metadata"]

        prefix = (
            f"{PERSISTENT_PREFIX}{SOURCE}/{modality}/"
            f"{record['species']}/{version}/"
        )

        # Check that the asset belongs to the correct source and version.
        if (
            not record["persistent_key"].startswith(prefix)
            or metadata.get("dataset-version") != version
            or metadata.get("pair-id") != record["pair_id"]
            or metadata.get("source-repo") != config["hf_repo"]
            or metadata.get("source-revision") != config["hf_revision"]
        ):
            raise ValueError(
                f"Unexpected source: {record['persistent_key']}"
            )

        # Prevent collisions when changing file extensions.
        destination = target_key(
            record["persistent_key"],
            extension
        )

        if destination in seen:
            raise ValueError(
                f"Formatted key collision: {destination}"
            )

        seen.add(destination)

    return (
        records,
        key,
        hashlib.sha256(raw).hexdigest()
    )


def read_source(s3, record):
    """Read and verify an original persistent asset."""

    key = record["persistent_key"]

    raw, response = read_object(
        s3, SOURCE_BUCKET, key
    )

    # Verify that the original file has not changed.
    if (
        len(raw) != record["size_bytes"]
        or hashlib.sha256(raw).hexdigest() != record["sha256"]
    ):
        raise ValueError(
            f"Persistent file integrity mismatch: {key}"
        )

    metadata = response.get("Metadata", {})

    # Check the provenance information recorded previously.
    if (
        metadata.get("sha256") != record["sha256"]
        or any(
            metadata.get(k) != v
            for k, v in record["metadata"].items()
        )
    ):
        raise ValueError(
            f"Persistent metadata mismatch: {key}"
        )

    return raw


def store_formatted(
    s3, record, extension, content_type,
    data, action, details
):
    """Store formatted data and preserve its lineage."""

    key = target_key(
        record["persistent_key"],
        extension
    )

    # Calculate the hash of the formatted contents.
    checksum = hashlib.sha256(data).hexdigest()

    # Preserve the original source metadata and add formatting metadata.
    metadata = {
        **record["metadata"],
        **details,
        "original-key": record["persistent_key"],
        "source-sha256": record["sha256"],
        "sha256": checksum,
        "format-action": action
    }

    # Check whether this formatted object already exists.
    existing = head_if_exists(
        s3, TARGET_BUCKET, key
    )

    if existing is not None:

        # Never silently overwrite conflicting formatted objects.
        if (
            existing["ContentLength"] != len(data)
            or existing.get("ContentType") != content_type
            or any(
                existing.get("Metadata", {}).get(k) != v
                for k, v in metadata.items()
            )
        ):
            raise ValueError(
                f"Existing formatted object conflicts: {key}"
            )

        status = "skipped"

    else:

        # Upload the standardized file.
        s3.put_object(
            Bucket=TARGET_BUCKET,
            Key=key,
            Body=data,
            ContentType=content_type,
            Metadata=metadata
        )

        status = action

    # Verify the actual stored bytes, for both new and existing objects.
    stored, info = read_object(
        s3, TARGET_BUCKET, key
    )

    if (
        len(stored) != len(data)
        or hashlib.sha256(stored).hexdigest() != checksum
        or info.get("ContentType") != content_type
        or any(
            info.get("Metadata", {}).get(k) != v
            for k, v in metadata.items()
        )
    ):
        raise ValueError(
            f"Formatted object integrity mismatch: {key}"
        )

    # Record the stable result for the formatting manifest.
    # The result remains the same even if a later run skips the object.
    row = {
        "pair_id": record["pair_id"],
        "species": record["species"],
        "modality": record["modality"],
        "persistent_key": record["persistent_key"],
        "formatted_key": key,
        "size_before": record["size_bytes"],
        "size_after": len(data),
        "source_sha256": record["sha256"],
        "sha256": checksum,
        "format_action": action,
        "metadata": metadata
    }

    return status, row


def save_manifest(s3, key, manifest):
    """Create the formatting manifest without overwriting it."""

    if head_if_exists(s3, TARGET_BUCKET, key) is not None:

        raw, _ = read_object(
            s3, TARGET_BUCKET, key
        )

        # An existing manifest must describe the same results.
        if json.loads(raw) != manifest:
            raise ValueError(
                f"Formatted manifest conflicts: {key}"
            )

        return

    raw = json.dumps(
        manifest,
        indent=2,
        sort_keys=True
    ).encode("utf-8")

    s3.put_object(
        Bucket=TARGET_BUCKET,
        Key=key,
        Body=raw,
        ContentType="application/json"
    )


def run_formatter(
    modality, extension, content_type, format_asset
):
    """Run the common formatting process for a specific modality."""

    # Configure logging separately for each modality.
    LOG_DIR.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                LOG_DIR / f"format_{modality}.log",
                encoding="utf-8"
            )
        ]
    )

    counts = Counter()
    rows = []

    try:

        # Load the dataset configuration.
        with CONFIG_FILE.open(encoding="utf-8") as file:
            config = json.load(file)

        # Reuse the common MinIO connection.
        s3 = get_minio_client()

        # Verify access to both storage zones.
        s3.head_bucket(Bucket=SOURCE_BUCKET)
        s3.head_bucket(Bucket=TARGET_BUCKET)

        # Read the expected assets from the persistent manifest.
        records, source_manifest, manifest_hash = load_records(
            s3, config, modality, extension
        )

        LOGGER.info(
            "Formatting %d %s assets",
            len(records),
            modality
        )

        # Process one original object at a time.
        for position, record in enumerate(records, 1):

            try:

                # Read and verify the original file.
                raw = read_source(s3, record)

                # Apply the modality-specific formatting function.
                data, action, details = format_asset(raw)

                # Store and verify the formatted object.
                status, row = store_formatted(
                    s3,
                    record,
                    extension,
                    content_type,
                    data,
                    action,
                    details
                )

            except Exception:

                LOGGER.exception(
                    "Failed to format: %s",
                    record["persistent_key"]
                )

                raise

            counts[status] += 1
            rows.append(row)

            if position % 100 == 0 or position == len(records):

                LOGGER.info(
                    "Processed %d/%d",
                    position,
                    len(records)
                )

        # Save a completed manifest only after processing all assets.
        key = (
            f"manifests/{SOURCE}/"
            f"{config['dataset_version']}/{modality}.json"
        )

        manifest = {
            "dataset_version": config["dataset_version"],
            "modality": modality,
            "source_manifest": source_manifest,
            "source_manifest_sha256": manifest_hash,
            "total_objects": len(rows),
            "records": rows
        }

        save_manifest(s3, key, manifest)

        # Print the final formatting summary.
        LOGGER.info(
            "Copied unchanged: %d",
            counts["copied"]
        )

        LOGGER.info(
            "Converted: %d",
            counts["converted"]
        )

        LOGGER.info(
            "Already formatted: %d",
            counts["skipped"]
        )

        LOGGER.info(
            "Total processed: %d",
            len(rows)
        )

        LOGGER.info(
            "Formatting completed: %s",
            key
        )

    except Exception:

        # Stop rather than silently accepting an incomplete dataset.
        LOGGER.exception(
            "Formatting failed for %s",
            modality
        )

        raise SystemExit(1)