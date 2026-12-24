"""Transfer verified source assets to Persistent Landing."""

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from datetime import timezone
from pathlib import Path, PurePosixPath

from botocore.exceptions import ClientError
from minio_client import get_minio_client


# Locate the project configuration.
PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_FILE = PROJECT_DIR / "dataset_config.json"
LOG_DIR = PROJECT_DIR / "logs"

BUCKET = "landingzone"

TEMPORAL = "temporal_landing/"
PERSISTENT = "persistent_landing/"

SOURCE = "huggingface_cub200"

LOGGER = logging.getLogger(__name__)


def head_if_exists(s3, key):
    """Return object information if the object exists."""

    try:
        return s3.head_object(
            Bucket=BUCKET,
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


def read_manifest(s3, key, optional=False):
    """Read a JSON manifest and its storage information."""

    try:
        response = s3.get_object(
            Bucket=BUCKET,
            Key=key
        )

    except ClientError as error:

        if optional and error.response["Error"]["Code"] in (
            "404", "NoSuchKey", "NotFound"
        ):
            return None

        raise

    # Read the manifest and close the connection.
    body = response["Body"]

    try:
        raw = body.read()
    finally:
        body.close()

    return {
        "data": json.loads(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "last_modified": response["LastModified"]
    }


def build_transfer_plan(selection, config, timestamp):
    """Create the list of expected source and destination objects."""

    # Make sure the manifest matches the current ingestion configuration.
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

    if selection["configuration"] != expected_config:
        raise ValueError(
            "Selection manifest does not match dataset_config.json"
        )

    records = selection["records"]

    expected_species = (
        config["species_end"] - config["species_start"] + 1
    )

    expected_pairs = (
        expected_species * config["images_per_species"]
    )

    # Check that the manifest contains the expected number of identifiers.
    if (
        len(records) != expected_pairs
        or selection["selected_count"] != expected_pairs
    ):
        raise ValueError("Unexpected number of selected identifiers")

    # Verify the balance of the selected species.
    species_counts = Counter(
        record["species"] for record in records
    )

    if len(species_counts) != expected_species:
        raise ValueError("Unexpected number of species")

    species_numbers = []

    for species, count in species_counts.items():

        match = re.fullmatch(r"(\d{3})\..+", species)

        if match is None:
            raise ValueError(f"Invalid species name: {species}")

        species_numbers.append(int(match.group(1)))

        if count != config["images_per_species"]:
            raise ValueError(
                f"Unbalanced selection for species: {species}"
            )

    if sorted(species_numbers) != list(range(
        config["species_start"],
        config["species_end"] + 1
    )):
        raise ValueError("Unexpected species in selection manifest")

    assets = []
    seen_pairs = set()
    seen_keys = set()

    for record in records:

        species = record["species"]
        pair_id = record["pair_id"]

        # Every selected source identifier must be unique.
        if pair_id in seen_pairs:
            raise ValueError(f"Duplicate identifier: {pair_id}")

        seen_pairs.add(pair_id)

        # Each identifier must have one image and one text file.
        for modality, field, archive_name in (
            ("images", "image", "images.zip"),
            ("text", "text", "text.zip")
        ):

            member = record[f"{field}_member"]
            filename = PurePosixPath(member).name

            # Verify that both files share the same source identifier.
            stem = PurePosixPath(member).stem

            if pair_id != f"{species}/{stem}":
                raise ValueError(
                    f"Inconsistent source identifier: {member}"
                )

            if record[f"{field}_archive"] != archive_name:
                raise ValueError("Unexpected source archive")

            source_key = record[f"{field}_key"]

            # Check the expected temporal location.
            expected_key = (
                f"{TEMPORAL}{modality}/{species}/"
                f"{config['dataset_version']}/{filename}"
            )

            if source_key != expected_key:
                raise ValueError(
                    f"Unexpected temporal key: {source_key}"
                )

            if source_key in seen_keys:
                raise ValueError(
                    f"Duplicate temporal key: {source_key}"
                )

            seen_keys.add(source_key)

            # Preserve the original naming convention from Part 1.
            # The timestamp is fixed for this dataset selection.
            new_filename = (
                f"{SOURCE}_{timestamp}_{filename}"
            )

            destination_key = (
                f"{PERSISTENT}{SOURCE}/{modality}/"
                f"{species}/{config['dataset_version']}/"
                f"{new_filename}"
            )

            # Define the source metadata that must be preserved.
            metadata = {
                "pair-id": pair_id,
                "dataset-version": config["dataset_version"],
                "source-repo": config["hf_repo"],
                "source-revision": config["hf_revision"],
                "source-archive": archive_name,
                "source-member": member
            }

            assets.append({
                "pair_id": pair_id,
                "species": species,
                "modality": modality,
                "temporal_key": source_key,
                "persistent_key": destination_key,
                "metadata": metadata
            })

    return assets


def check_object_info(info, expected_metadata):
    """Verify the provenance metadata of an object."""

    metadata = info.get("Metadata", {})

    # Check that the object belongs to the expected source and version.
    for field, expected_value in expected_metadata.items():

        if metadata.get(field) != expected_value:
            raise ValueError(
                f"Unexpected object metadata: {field}"
            )

    # The ingestion script must have recorded the original SHA-256 hash.
    checksum = metadata.get("sha256", "")

    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Missing or invalid SHA-256 metadata")

    return info["ContentLength"], checksum


def preflight(s3, assets, previous_manifest):
    """Check all expected objects before copying or deleting anything."""

    records = []
    pending = []
    cleanup_keys = []

    for position, asset in enumerate(assets, 1):

        source_info = head_if_exists(
            s3, asset["temporal_key"]
        )

        destination_info = head_if_exists(
            s3, asset["persistent_key"]
        )

        # A first transfer requires all original temporal objects.
        # Missing temporal objects are allowed only after a recorded transfer.
        if source_info is None:

            if previous_manifest is None or destination_info is None:
                raise RuntimeError(
                    f"Missing source: {asset['temporal_key']}"
                )

            info = destination_info

        else:

            info = source_info

            # Only selected temporal keys can be removed later.
            cleanup_keys.append(asset["temporal_key"])

        # Read the expected size and original checksum.
        size, checksum = check_object_info(
            info,
            asset["metadata"]
        )

        # Check existing persistent objects instead of overwriting them.
        if destination_info is not None:

            destination_size, destination_checksum = check_object_info(
                destination_info,
                asset["metadata"]
            )

            if (
                destination_size != size
                or destination_checksum != checksum
            ):
                raise ValueError(
                    f"Persistent object conflict: "
                    f"{asset['persistent_key']}"
                )

        else:

            # This asset still needs to be transferred.
            pending.append(asset)

        # Record the expected integrity information.
        records.append({
            **asset,
            "size_bytes": size,
            "sha256": checksum
        })

        if position % 500 == 0:
            LOGGER.info(
                "Preflight checked %d/%d objects",
                position,
                len(assets)
            )

    return records, pending, cleanup_keys


def copy_asset(s3, asset):
    """Copy the original object and preserve all source metadata."""

    # Copy directly within MinIO rather than downloading and re-uploading.
    s3.copy_object(
        Bucket=BUCKET,
        CopySource={
            "Bucket": BUCKET,
            "Key": asset["temporal_key"]
        },
        Key=asset["persistent_key"],

        # Preserve the original object metadata.
        MetadataDirective="COPY"
    )


def verify_destination(s3, record):
    """Check the persistent object's actual contents."""

    response = s3.get_object(
        Bucket=BUCKET,
        Key=record["persistent_key"]
    )

    body = response["Body"]

    digest = hashlib.sha256()
    total_bytes = 0

    try:

        # Confirm that the metadata was preserved.
        size, checksum = check_object_info(
            response,
            record["metadata"]
        )

        if (
            size != record["size_bytes"]
            or checksum != record["sha256"]
        ):
            raise ValueError(
                f"Metadata or size mismatch: "
                f"{record['persistent_key']}"
            )

        # Calculate the hash of the actual persistent file contents.
        # Read in chunks to avoid loading large files into memory.
        while True:

            chunk = body.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)
            total_bytes += len(chunk)

    finally:

        body.close()

    # Compare the copied file against the original ingestion fingerprint.
    if (
        total_bytes != record["size_bytes"]
        or digest.hexdigest() != record["sha256"]
    ):
        raise RuntimeError(
            f"Integrity verification failed: "
            f"{record['persistent_key']}"
        )


def main():

    # Allow verification without transferring or deleting files.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the expected assets without changing MinIO"
    )

    args = parser.parse_args()

    # Configure persistent logging.
    LOG_DIR.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                LOG_DIR / "persistent_landing.log",
                encoding="utf-8"
            )
        ]
    )

    # Read the selected dataset version.
    with CONFIG_FILE.open(encoding="utf-8") as file:
        config = json.load(file)

    version = config["dataset_version"]

    # Reuse the common MinIO connection.
    s3 = get_minio_client()

    s3.head_bucket(Bucket=BUCKET)

    # Locate the ingestion and persistent transfer manifests.
    manifest_prefix = f"manifests/{SOURCE}/{version}/"

    selection_key = manifest_prefix + "selection.json"
    persistent_manifest_key = manifest_prefix + "persistent.json"

    # Read the original selection produced during ingestion.
    selection_info = read_manifest(
        s3, selection_key
    )

    selection = selection_info["data"]

    # Use the selection manifest's creation/upload time.
    # This avoids generating different names on every rerun.
    timestamp = selection_info["last_modified"].astimezone(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    # Create the list of expected objects and their permanent paths.
    assets = build_transfer_plan(
        selection,
        config,
        timestamp
    )

    # Check if this dataset was transferred previously.
    previous = read_manifest(
        s3,
        persistent_manifest_key,
        optional=True
    )

    previous_manifest = (
        previous["data"] if previous is not None else None
    )

    # Verify every expected source object before starting the transfer.
    records, pending, cleanup_keys = preflight(
        s3,
        assets,
        previous_manifest
    )

    # Record both the temporal and persistent object keys.
    persistent_manifest = {
        "dataset_version": version,
        "source_selection_key": selection_key,
        "source_selection_sha256": selection_info["sha256"],
        "total_objects": len(records),
        "records": records
    }

    # Prevent silent changes to an already completed dataset version.
    if (
        previous_manifest is not None
        and previous_manifest != persistent_manifest
    ):
        raise ValueError(
            "Persistent manifest conflicts with current transfer plan"
        )

    LOGGER.info(
        "Matched identifiers: %d",
        selection["selected_count"]
    )

    LOGGER.info("Expected objects: %d", len(records))
    LOGGER.info("Temporal objects present: %d", len(cleanup_keys))
    LOGGER.info("Objects requiring transfer: %d", len(pending))
    LOGGER.info(
        "Existing persistent objects: %d",
        len(records) - len(pending)
    )

    # Stop here when only preflight verification was requested.
    if args.verify_only:

        LOGGER.info("Preflight verification completed successfully")
        LOGGER.info("No MinIO objects were copied or deleted")

        return

    # Copy only the assets that are missing from Persistent Landing.
    for position, asset in enumerate(pending, 1):

        copy_asset(s3, asset)

        if position % 100 == 0 or position == len(pending):

            LOGGER.info(
                "Copied %d/%d objects",
                position,
                len(pending)
            )

    # Verify the contents of every persistent object.
    # No temporal file is deleted until all these checks pass.
    for position, record in enumerate(records, 1):

        verify_destination(s3, record)

        if position % 100 == 0 or position == len(records):

            LOGGER.info(
                "Integrity verified %d/%d objects",
                position,
                len(records)
            )

    # Save the transfer manifest only after successful verification.
    if previous_manifest is None:

        s3.put_object(
            Bucket=BUCKET,
            Key=persistent_manifest_key,
            Body=json.dumps(
                persistent_manifest,
                indent=2,
                sort_keys=True
            ).encode("utf-8"),
            ContentType="application/json"
        )

    LOGGER.info(
        "Persistent manifest ready: %s",
        persistent_manifest_key
    )

    # Delete only the selected temporal objects.
    # Do not delete unrelated assets or folder markers.
    for position, key in enumerate(cleanup_keys, 1):

        s3.delete_object(
            Bucket=BUCKET,
            Key=key
        )

        if position % 100 == 0 or position == len(cleanup_keys):

            LOGGER.info(
                "Removed %d/%d temporal objects",
                position,
                len(cleanup_keys)
            )

    # Final execution summary.
    LOGGER.info("Objects copied: %d", len(pending))
    LOGGER.info(
        "Already persistent: %d",
        len(records) - len(pending)
    )
    LOGGER.info("Objects verified: %d", len(records))
    LOGGER.info("Temporal objects removed: %d", len(cleanup_keys))

    LOGGER.info("Persistent Landing completed successfully")


if __name__ == "__main__":

    try:
        main()

    except Exception:

        LOGGER.exception("Persistent Landing failed")

        raise SystemExit(1)