"""Common Trusted Zone storage, lineage and reporting functions."""

import csv
import hashlib
import json
import logging
from pathlib import Path

from botocore.exceptions import ClientError
from minio_client import get_minio_client


# Define project paths and MinIO buckets.
PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_BUCKET = "formattedzone"
TARGET_BUCKET = "trustedzone"

SOURCE = "huggingface_cub200"
QUALITY_POLICY = "v1"

LOGGER = logging.getLogger(__name__)


def sha256(data):
    """Calculate the SHA-256 checksum of an asset."""
    return hashlib.sha256(data).hexdigest()


def read_object(s3, bucket, key):
    """Read an object and close the MinIO response stream."""

    response = s3.get_object(Bucket=bucket, Key=key)
    body = response["Body"]

    try:
        return body.read(), response
    finally:
        body.close()


def exists(s3, bucket, key):
    """Check whether an object already exists."""

    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True

    except ClientError as error:
        if error.response["Error"]["Code"] in (
            "404", "NoSuchKey", "NotFound"
        ):
            return False

        # Do not treat connection or permission errors as missing files.
        raise


def ensure_bucket(s3):
    """Create the Trusted Zone bucket if necessary."""

    try:
        s3.head_bucket(Bucket=TARGET_BUCKET)

    except ClientError as error:
        if error.response["Error"]["Code"] in (
            "404", "NoSuchBucket", "NotFound"
        ):
            s3.create_bucket(Bucket=TARGET_BUCKET)
        else:
            raise


def load_manifest(s3, config, modality):
    """Load the completed Formatted Zone manifest."""

    version = config["dataset_version"]
    base = f"manifests/{SOURCE}/{version}"
    key = f"{base}/{modality}.json"

    raw, _ = read_object(s3, SOURCE_BUCKET, key)
    manifest = json.loads(raw)

    # Calculate the expected number of assets using dataset_config.json.
    expected = (
        config["species_end"] - config["species_start"] + 1
    ) * config["images_per_species"]

    records = manifest["records"]

    # Verify the dataset version, modality and number of unique assets.
    if (
        manifest["dataset_version"] != version
        or manifest["modality"] != modality
        or manifest["total_objects"] != expected
        or len(records) != expected
        or len({r["pair_id"] for r in records}) != expected
        or len({r["formatted_key"] for r in records}) != expected
    ):
        raise ValueError(
            "Formatted manifest does not match the dataset configuration"
        )

    # Verify that formatting used the correct persistent transfer.
    persistent_key = f"{base}/persistent.json"

    persistent_raw, _ = read_object(
        s3, "landingzone", persistent_key
    )

    persistent = json.loads(persistent_raw)

    selection_key = f"{base}/selection.json"

    selection_raw, _ = read_object(
        s3, "landingzone", selection_key
    )

    selection = json.loads(selection_raw)

    # These configuration fields determine the original data selection.
    fields = (
        "dataset_version",
        "hf_repo",
        "hf_revision",
        "species_start",
        "species_end",
        "images_per_species",
        "random_seed"
    )

    if (
        manifest["source_manifest"] != persistent_key
        or manifest["source_manifest_sha256"] != sha256(persistent_raw)
        or persistent["source_selection_key"] != selection_key
        or persistent["source_selection_sha256"] != sha256(selection_raw)
        or selection["configuration"] != {
            field: config[field] for field in fields
        }
    ):
        raise ValueError(
            "Source selection or persistent manifest has changed"
        )

    # Verify the expected paths and metadata.
    for record in records:

        prefix = (
            f"{SOURCE}/{modality}/"
            f"{record['species']}/{version}/"
        )

        if (
            record["modality"] != modality
            or not record["formatted_key"].startswith(prefix)
            or record["metadata"]["pair-id"] != record["pair_id"]
            or record["metadata"]["dataset-version"] != version
        ):
            raise ValueError(
                f"Unexpected formatted record: {record['formatted_key']}"
            )

    # Consistent ordering makes duplicate handling reproducible.
    return (
        sorted(records, key=lambda r: r["pair_id"]),
        key,
        sha256(raw)
    )


def read_formatted(s3, record):
    """Read a formatted asset and verify its integrity."""

    key = record["formatted_key"]

    data, response = read_object(
        s3, SOURCE_BUCKET, key
    )

    metadata = response.get("Metadata", {})

    # Compare the actual object with its formatted manifest.
    if (
        len(data) != record["size_after"]
        or sha256(data) != record["sha256"]
        or any(
            metadata.get(k) != v
            for k, v in record["metadata"].items()
        )
    ):
        raise ValueError(
            f"Formatted object integrity mismatch: {key}"
        )

    return data


def exclude(row, reason):
    """Record an exclusion without deleting the original asset."""

    row.update(
        status="excluded",
        quality_action="excluded",
        reason=reason,
        trusted_key=None,
        trusted_sha256=None,
        after=None
    )


def store_trusted(s3, record, row, data, content_type):
    """Store an accepted asset and preserve its lineage."""

    key = row["trusted_key"]

    # Preserve the original metadata and add Trusted Zone information.
    metadata = {
        **record["metadata"],
        "formatted-key": record["formatted_key"],
        "formatted-sha256": record["sha256"],
        "sha256": row["trusted_sha256"],
        "quality-action": row["quality_action"],
        "quality-policy": QUALITY_POLICY
    }

    # Do not upload the same object again.
    already_exists = exists(s3, TARGET_BUCKET, key)

    if not already_exists:
        s3.put_object(
            Bucket=TARGET_BUCKET,
            Key=key,
            Body=data,
            ContentType=content_type,
            Metadata=metadata
        )

    # Verify both newly uploaded and previously trusted objects.
    stored, response = read_object(
        s3, TARGET_BUCKET, key
    )

    if (
        sha256(stored) != row["trusted_sha256"]
        or response.get("ContentType") != content_type
        or any(
            response.get("Metadata", {}).get(k) != v
            for k, v in metadata.items()
        )
    ):
        raise ValueError(
            f"Existing Trusted Zone object conflicts: {key}"
        )

    return already_exists


def save_report(rows, path):
    """Save comparable before/after quality metrics."""

    flat_rows = []

    for row in rows:

        # Convert the nested quality records into CSV columns.
        flat = {
            k: v
            for k, v in row.items()
            if k not in ("before", "after", "flags")
        }

        flat["flags"] = "; ".join(row["flags"])

        # Use explicit before_ and after_ prefixes.
        for stage in ("before", "after"):
            for name, value in (row[stage] or {}).items():
                flat[f"{stage}_{name}"] = value

        flat_rows.append(flat)

    fields = list(
        dict.fromkeys(
            k for row in flat_rows for k in row
        )
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    # Write a temporary file first to avoid incomplete CSV reports.
    temporary = path.with_suffix(".tmp")

    with temporary.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(flat_rows)

    temporary.replace(path)


def run_trust(
    modality,
    content_type,
    inspect,
    resolve_duplicates
):
    """Execute the common Trusted Zone processing pipeline."""

    # Configure console and file logging.
    log_dir = PROJECT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                log_dir / f"trust_{modality}.log",
                encoding="utf-8"
            )
        ]
    )

    # Read the shared dataset configuration.
    with (PROJECT_DIR / "dataset_config.json").open(
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    version = config["dataset_version"]

    # Reuse the centralized MinIO connection.
    s3 = get_minio_client()
    ensure_bucket(s3)

    records, source_key, source_hash = load_manifest(
        s3, config, modality
    )

    rows = []

    # First pass: inspect each asset without keeping all files in memory.
    for position, record in enumerate(records, 1):

        raw = read_formatted(s3, record)

        # Execute the modality-specific quality function.
        result = inspect(raw)
        output = result.pop("output")

        row = {
            "pair_id": record["pair_id"],
            "species": record["species"],
            "formatted_key": record["formatted_key"],
            "formatted_sha256": record["sha256"],
            "trusted_key": record["formatted_key"],
            "trusted_sha256": (
                sha256(output) if output is not None else None
            ),
            "status": "trusted",
            "quality_action": (
                "unchanged" if output == raw else "cleaned"
            ),
            **result
        }

        # Exclude assets that failed the quality checks.
        if output is None:
            exclude(row, result["reason"])

        rows.append(row)

        if position % 100 == 0 or position == len(records):
            LOGGER.info(
                "Inspected %d/%d %s",
                position,
                len(records),
                modality
            )

    # Resolve duplicate groups before uploading trusted assets.
    resolve_duplicates(rows)

    accepted = [
        row for row in rows
        if row["status"] == "trusted"
    ]

    # Prepare a manifest containing all quality decisions.
    manifest = {
        "dataset_version": version,
        "modality": modality,
        "quality_policy": QUALITY_POLICY,
        "source_manifest": source_key,
        "source_manifest_sha256": source_hash,
        "total_objects": len(rows),
        "accepted_count": len(accepted),
        "excluded_count": len(rows) - len(accepted),
        "records": rows
    }

    manifest_key = (
        f"manifests/{SOURCE}/{version}/{modality}.json"
    )

    manifest_exists = exists(
        s3, TARGET_BUCKET, manifest_key
    )

    # Prevent silent changes to an already completed dataset version.
    if manifest_exists:

        old, _ = read_object(
            s3, TARGET_BUCKET, manifest_key
        )

        if json.loads(old) != manifest:
            raise ValueError(
                "Quality decisions changed. "
                "Use a new dataset version."
            )

    # Check that Trusted Zone contains no unexpected assets
    # belonging to this dataset version.
    expected_keys = {
        row["trusted_key"] for row in accepted
    }

    prefix = f"{SOURCE}/{modality}/"

    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(
        Bucket=TARGET_BUCKET,
        Prefix=prefix
    ):
        for obj in page.get("Contents", []):

            key = obj["Key"]
            parts = key.split("/")

            if (
                not key.endswith("/")
                and len(parts) >= 5
                and parts[3] == version
            ):
                if key not in expected_keys:
                    raise ValueError(
                        f"Unexpected Trusted Zone asset: {key}"
                    )

    written = 0
    skipped = 0

    # Second pass: upload only the accepted assets.
    for record, row in zip(records, rows):

        if row["status"] != "trusted":

            LOGGER.warning(
                "Excluded %s: %s",
                row["pair_id"],
                row["reason"]
            )

            continue

        raw = read_formatted(s3, record)

        # Reuse the original bytes if cleaning was unnecessary.
        if row["quality_action"] == "unchanged":
            output = raw
        else:
            output = inspect(raw)["output"]

        # Verify that the output matches the original quality decision.
        if (
            output is None
            or sha256(output) != row["trusted_sha256"]
        ):
            raise ValueError(
                f"Quality output changed: {row['pair_id']}"
            )

        if store_trusted(
            s3, record, row, output, content_type
        ):
            skipped += 1
        else:
            written += 1

    # Publish the completed manifest only after storage verification.
    if not manifest_exists:

        s3.put_object(
            Bucket=TARGET_BUCKET,
            Key=manifest_key,
            Body=json.dumps(
                manifest,
                indent=2,
                sort_keys=True
            ).encode("utf-8"),
            ContentType="application/json"
        )

    # Save quality reports separately for each dataset version.
    name = "image" if modality == "images" else "text"

    report = (
        PROJECT_DIR
        / "quality_reports"
        / version
        / f"{name}_quality.csv"
    )

    save_report(rows, report)

    # Print the quality and storage summary.
    LOGGER.info("Total inspected: %d", len(rows))
    LOGGER.info("Accepted: %d", len(accepted))

    LOGGER.info(
        "Unchanged: %d",
        sum(r["quality_action"] == "unchanged" for r in rows)
    )

    LOGGER.info(
        "Cleaned: %d",
        sum(r["quality_action"] == "cleaned" for r in rows)
    )

    LOGGER.info(
        "Excluded: %d",
        len(rows) - len(accepted)
    )

    LOGGER.info(
        "Flagged (accepted): %d",
        sum(bool(r["flags"]) for r in accepted)
    )

    LOGGER.info(
        "Newly stored: %d; Already trusted: %d",
        written,
        skipped
    )

    LOGGER.info("Quality report: %s", report)
    LOGGER.info("Trusted manifest: %s", manifest_key)