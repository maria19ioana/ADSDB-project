"""Common storage and lineage functions for training data preparation."""

import hashlib
import json
import logging
from pathlib import Path

from botocore.exceptions import ClientError
from minio_client import get_minio_client


# Define the project root and the relevant MinIO buckets.
PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE = "huggingface_cub200"
TRUSTED_BUCKET = "trustedzone"
TRAINING_BUCKET = "trainingdatazone"


# Configuration fields used for the original data selection.
SELECTION_FIELDS = (
    "dataset_version",
    "hf_repo",
    "hf_revision",
    "species_start",
    "species_end",
    "images_per_species",
    "random_seed"
)


def load_config():
    """Read the shared dataset settings from the project root."""

    with (PROJECT_DIR / "dataset_config.json").open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def configure_logging(name):
    """Record progress in both the terminal and a log file."""

    log_dir = PROJECT_DIR / "logs"
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                log_dir / f"{name}.log",
                encoding="utf-8"
            )
        ]
    )

    return logging.getLogger(name)


def sha256(data):
    """Calculate a checksum for an asset or manifest."""

    return hashlib.sha256(data).hexdigest()


def manifest_key(version, filename):
    """Keep manifests organized by source and dataset version."""

    return f"manifests/{SOURCE}/{version}/{filename}"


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


def read_manifest(s3, bucket, key):
    """Read a JSON manifest and calculate its checksum."""

    raw, _ = read_object(
        s3,
        bucket,
        key
    )

    return json.loads(raw), sha256(raw)


def ensure_bucket(s3):
    """Create the Training Data Zone bucket if necessary."""

    try:

        s3.head_bucket(
            Bucket=TRAINING_BUCKET
        )

    except ClientError as error:

        if error.response["Error"]["Code"] in (
            "404",
            "NoSuchBucket",
            "NotFound"
        ):

            s3.create_bucket(
                Bucket=TRAINING_BUCKET
            )

        else:
            raise


def exists(s3, bucket, key):
    """Check whether an object already exists."""

    try:

        s3.head_object(
            Bucket=bucket,
            Key=key
        )

        return True

    except ClientError as error:

        if error.response["Error"]["Code"] in (
            "404",
            "NoSuchKey",
            "NotFound"
        ):

            return False

        # Do not treat connection or permission errors
        # as missing objects.
        raise


def save_manifest(s3, key, manifest):
    """Publish a reproducible manifest without overwriting it."""

    # Convert the manifest into deterministic JSON bytes.
    raw = json.dumps(
        manifest,
        indent=2,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")

    checksum = sha256(raw)

    # Store information about the manifest as object metadata.
    metadata = {
        "dataset-version": manifest["dataset_version"],
        "sha256": checksum
    }

    already_exists = exists(
        s3,
        TRAINING_BUCKET,
        key
    )

    # Do not create the same manifest again.
    if not already_exists:

        s3.put_object(
            Bucket=TRAINING_BUCKET,
            Key=key,
            Body=raw,
            ContentType="application/json",
            Metadata=metadata
        )

    # Verify both new and previously stored manifests.
    stored, response = read_object(
        s3,
        TRAINING_BUCKET,
        key
    )

    if (
        stored != raw
        or response.get("ContentType") != "application/json"
        or any(
            response.get("Metadata", {}).get(k) != v
            for k, v in metadata.items()
        )
    ):

        raise ValueError(
            f"Existing manifest conflicts: {key}. "
            "Do not overwrite a completed artifact."
        )

    return already_exists, checksum


def index_records(records, expected, label):
    """Index records using their original image-text identifier."""

    indexed = {
        record["pair_id"]: record
        for record in records
    }

    # Verify that no source identifiers are missing or duplicated.
    if (
        len(records) != expected
        or len(indexed) != expected
        or "" in indexed
    ):

        raise ValueError(
            f"Invalid record count or duplicate ID: {label}"
        )

    return indexed


def load_trusted_inputs(s3, config):
    """Validate the source manifest chain and return trusted records."""

    version = config["dataset_version"]

    # Calculate the expected number of originally selected images.
    expected = (
        config["species_end"]
        - config["species_start"] + 1
    ) * config["images_per_species"]

    # Read the original selection manifest.
    selection_path = manifest_key(
        version,
        "selection.json"
    )

    selection, selection_hash = read_manifest(
        s3,
        "landingzone",
        selection_path
    )

    settings = {
        field: config[field]
        for field in SELECTION_FIELDS
    }

    # Verify that the original selection matches
    # our current dataset configuration.
    if (
        selection["configuration"] != settings
        or selection["selected_count"] != expected
    ):

        raise ValueError(
            "Current settings do not match the original selection"
        )

    selected = index_records(
        selection["records"],
        expected,
        "selection"
    )

    # Read the Persistent Landing manifest.
    persistent_path = manifest_key(
        version,
        "persistent.json"
    )

    persistent, persistent_hash = read_manifest(
        s3,
        "landingzone",
        persistent_path
    )

    # Verify that Persistent Landing used exactly this selection.
    if (
        persistent["dataset_version"] != version
        or persistent["source_selection_key"] != selection_path
        or persistent["source_selection_sha256"] != selection_hash
        or persistent["total_objects"] != expected * 2
        or len(persistent["records"]) != expected * 2
    ):

        raise ValueError(
            "Persistent Landing manifest does not match the selection"
        )

    trusted_inputs = {}
    lineage = {}

    # Validate both modalities independently.
    for modality in ("images", "text"):

        path = manifest_key(
            version,
            f"{modality}.json"
        )

        # Read the completed Formatted Zone manifest.
        formatted, formatted_hash = read_manifest(
            s3,
            "formattedzone",
            path
        )

        # Verify the connection between Formatted and Persistent Landing.
        if (
            formatted["dataset_version"] != version
            or formatted["modality"] != modality
            or formatted["source_manifest"] != persistent_path
            or formatted["source_manifest_sha256"] != persistent_hash
            or formatted["total_objects"] != expected
        ):

            raise ValueError(
                f"Invalid formatted manifest: {modality}"
            )

        formatted_rows = index_records(
            formatted["records"],
            expected,
            modality
        )

        # Read the completed Trusted Zone manifest.
        trusted, trusted_hash = read_manifest(
            s3,
            TRUSTED_BUCKET,
            path
        )

        # Verify the connection between Trusted and Formatted Zones.
        if (
            trusted["dataset_version"] != version
            or trusted["modality"] != modality
            or trusted["source_manifest"] != path
            or trusted["source_manifest_sha256"] != formatted_hash
            or trusted["total_objects"] != expected
        ):

            raise ValueError(
                f"Invalid trusted manifest: {modality}"
            )

        rows = index_records(
            trusted["records"],
            expected,
            modality
        )

        # Every originally selected identifier must appear,
        # including identifiers whose assets were excluded.
        if (
            rows.keys() != selected.keys()
            or formatted_rows.keys() != selected.keys()
        ):

            raise ValueError(
                f"Source IDs do not match: {modality}"
            )

        accepted_count = 0

        for pair_id, row in rows.items():

            parent = formatted_rows[pair_id]
            species = selected[pair_id]["species"]

            prefix = (
                f"{SOURCE}/{modality}/"
                f"{species}/{version}/"
            )

            # Verify the species, object path and parent checksum.
            if (
                row["species"] != species
                or parent["species"] != species
                or not row["formatted_key"].startswith(prefix)
                or row["formatted_key"] != parent["formatted_key"]
                or row["formatted_sha256"] != parent["sha256"]
            ):

                raise ValueError(
                    f"Inconsistent lineage: {pair_id}"
                )

            # Accepted assets must contain valid Trusted Zone references.
            if row["status"] == "trusted":

                if (
                    row["trusted_key"] != row["formatted_key"]
                    or not row["trusted_sha256"]
                    or row["after"] is None
                    or row["quality_action"] not in (
                        "unchanged",
                        "cleaned"
                    )
                ):

                    raise ValueError(
                        f"Invalid accepted record: {pair_id}"
                    )

                accepted_count += 1

            # Excluded assets must not contain Trusted Zone references.
            elif (
                row["status"] != "excluded"
                or row["quality_action"] != "excluded"
                or row["trusted_key"] is not None
                or row["trusted_sha256"] is not None
            ):

                raise ValueError(
                    f"Invalid exclusion: {pair_id}"
                )

        # Verify the recorded quality statistics.
        if (
            trusted["accepted_count"] != accepted_count
            or trusted["excluded_count"] != expected - accepted_count
        ):

            raise ValueError(
                f"Inconsistent quality counts: {modality}"
            )

        # Store the records and their source manifest references.
        trusted_inputs[modality] = rows

        lineage[modality] = {
            "bucket": TRUSTED_BUCKET,
            "key": path,
            "sha256": trusted_hash,
            "quality_policy": trusted["quality_policy"]
        }

    return trusted_inputs, lineage, settings


def read_trusted_asset(
    s3,
    row,
    config,
    quality_policy,
    content_type
):
    """Read a trusted asset and verify its integrity."""

    raw, response = read_object(
        s3,
        TRUSTED_BUCKET,
        row["trusted_key"]
    )

    # Reconstruct the expected lineage metadata.
    metadata = {
        "pair-id": row["pair_id"],
        "dataset-version": config["dataset_version"],
        "source-repo": config["hf_repo"],
        "source-revision": config["hf_revision"],
        "formatted-key": row["formatted_key"],
        "formatted-sha256": row["formatted_sha256"],
        "sha256": row["trusted_sha256"],
        "quality-action": row["quality_action"],
        "quality-policy": quality_policy
    }

    # Verify the actual stored bytes, content type and metadata.
    # An unexpected storage modification must stop the pipeline.
    if (
        len(raw) != row["after"]["size_bytes"]
        or sha256(raw) != row["trusted_sha256"]
        or response.get("ContentType") != content_type
        or any(
            response.get("Metadata", {}).get(k) != v
            for k, v in metadata.items()
        )
    ):

        raise ValueError(
            f"Trusted asset integrity mismatch: "
            f"{row['trusted_key']}"
        )

    return raw

def load_candidate_manifest(s3, config):
    """Load the completed candidate manifest and verify its integrity."""

    version = config["dataset_version"]

    key = manifest_key(
        version,
        "candidate_pairs.json"
    )

    # Read the candidate manifest from the Training Data Zone.
    raw, response = read_object(
        s3,
        TRAINING_BUCKET,
        key
    )

    checksum = sha256(raw)
    metadata = response.get("Metadata", {})

    # Verify that the manifest has not been unexpectedly modified.
    if (
        metadata.get("sha256") != checksum
        or metadata.get("dataset-version") != version
        or response.get("ContentType") != "application/json"
    ):

        raise ValueError(
            "Candidate manifest integrity mismatch"
        )

    manifest = json.loads(raw)

    settings = {
        field: config[field]
        for field in SELECTION_FIELDS
    }

    # Verify that the candidate dataset belongs
    # to the current dataset configuration.
    if (
        manifest["dataset_version"] != version
        or manifest["schema_version"] != 1
        or manifest["artifact_type"] != "candidate_image_caption_pairs"
        or manifest["source_bucket"] != TRUSTED_BUCKET
        or manifest["source_selection"] != settings
    ):

        raise ValueError(
            "Candidate manifest does not match the dataset configuration"
        )

    # Verify that both parent Trusted Zone manifests remain unchanged.
    for modality in ("images", "text"):

        parent = manifest["source_manifests"][modality]

        expected_key = manifest_key(
            version,
            f"{modality}.json"
        )

        if (
            parent["bucket"] != TRUSTED_BUCKET
            or parent["key"] != expected_key
        ):

            raise ValueError(
                f"Unexpected source manifest: {modality}"
            )

        _, parent_hash = read_manifest(
            s3,
            TRUSTED_BUCKET,
            expected_key
        )

        if parent_hash != parent["sha256"]:

            raise ValueError(
                f"Source manifest changed: {modality}"
            )

    # Verify that every original image group is uniquely identified.
    groups = manifest["records"]

    index_records(
        groups,
        manifest["image_groups"],
        "candidate image groups"
    )

    expected = (
        config["species_end"]
        - config["species_start"] + 1
    ) * config["images_per_species"]

    # All original identifiers must be accounted for.
    if (
        manifest["original_identifiers"] != expected
        or len(groups) + manifest["excluded_identifiers"] != expected
    ):

        raise ValueError(
            "Unexpected candidate coverage"
        )

    caption_ids = set()

    # Verify the caption count and identifiers for each image.
    for group in groups:

        captions = group["captions"]

        if (
            not captions
            or len(captions) != group["caption_count"]
        ):

            raise ValueError(
                f"Invalid caption group: {group['pair_id']}"
            )

        for position, caption in enumerate(captions, 1):

            # Reconstruct the deterministic caption identifier.
            identifier = sha256(
                (
                    group["pair_id"]
                    + "\0"
                    + caption["caption"]
                ).encode("utf-8")
            )

            # Detect invalid or duplicated caption identifiers.
            if (
                caption["caption_index"] != position
                or caption["caption_id"] != identifier
                or not caption["caption"].strip()
                or identifier in caption_ids
            ):

                raise ValueError(
                    f"Invalid or duplicate caption ID: {identifier}"
                )

            caption_ids.add(identifier)

    # Verify the total number of candidate caption combinations.
    if len(caption_ids) != manifest["caption_pairs"]:

        raise ValueError(
            "Candidate caption count does not match"
        )

    return manifest, key, checksum