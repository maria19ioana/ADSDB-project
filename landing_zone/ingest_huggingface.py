"""Ingest original CUB-200 image and text assets into Temporal Landing."""

import hashlib
import json
import logging
import mimetypes
import random
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download
from minio_client import get_minio_client


# Locate the project root and configuration files.
PROJECT_DIR = Path(__file__).resolve().parent.parent

CONFIG_FILE = PROJECT_DIR / "dataset_config.json"
DOWNLOAD_DIR = PROJECT_DIR / "hf_downloads"
LOG_DIR = PROJECT_DIR / "logs"

BUCKET = "landingzone"
DESTINATION = "temporal_landing"

LOGGER = logging.getLogger(__name__)


def load_config():
    """Read and validate the ingestion settings."""

    with CONFIG_FILE.open(encoding="utf-8") as file:
        config = json.load(file)

    # Keep only the settings relevant to ingestion.
    # Train/validation/test ratios are used later.
    fields = (
        "dataset_version",
        "hf_repo",
        "hf_revision",
        "species_start",
        "species_end",
        "images_per_species",
        "random_seed"
    )

    config = {field: config[field] for field in fields}

    # Make sure the numerical parameters are integers.
    for field in (
        "species_start",
        "species_end",
        "images_per_species",
        "random_seed"
    ):
        if type(config[field]) is not int:
            raise ValueError(f"{field} must be an integer")

    # Validate the selected range of CUB-200 species.
    if not 1 <= config["species_start"] <= config["species_end"] <= 200:
        raise ValueError("Invalid CUB-200 species range")

    if config["images_per_species"] < 1:
        raise ValueError("images_per_species must be positive")

    # Ensure that the version can safely be used in an object key.
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        config["dataset_version"]
    ):
        raise ValueError("Invalid dataset_version")

    # Require a full commit hash instead of a changing branch name.
    if not re.fullmatch(r"[0-9a-f]{40}", config["hf_revision"]):
        raise ValueError("hf_revision must be a full Git commit hash")

    return config


def download_archive(config, filename):
    """Download a fixed version of an archive."""

    LOGGER.info("Downloading or reusing %s", filename)

    # Download the exact dataset revision specified in the configuration.
    # Already downloaded archives can be reused.
    return hf_hub_download(
        repo_id=config["hf_repo"],
        repo_type="dataset",
        revision=config["hf_revision"],
        filename=filename,
        local_dir=str(DOWNLOAD_DIR / config["hf_revision"])
    )


def index_archive(archive, extensions, config):
    """Index source files by species and original filename stem."""

    index = {}

    for member in archive.infolist():

        # Ignore directories inside the ZIP archive.
        if member.is_dir():
            continue

        # ZIP paths use forward slashes even on Windows.
        path = PurePosixPath(member.filename)

        # Ignore system files and unsupported extensions.
        if "__MACOSX" in path.parts:
            continue

        if path.suffix.lower() not in extensions:
            continue

        # Locate the species folder in the original path.
        for folder in path.parts[:-1]:

            match = re.fullmatch(r"(\d{3})\..+", folder)

            if match is None:
                continue

            number = int(match.group(1))

            # Keep only the species specified in dataset_config.json.
            if config["species_start"] <= number <= config["species_end"]:

                # Use the species and filename without its extension.
                # This identifier is shared by the image and text file.
                pair_id = (folder, path.stem)

                # Reject ambiguous identifiers instead of overwriting them.
                if pair_id in index:
                    raise ValueError(
                        f"Duplicate source identifier: {pair_id}"
                    )

                index[pair_id] = member

            break

    return index


def select_pairs(images, texts, config):
    """Select matched source assets for each species."""

    # Identify the assets present in both archives.
    matched = images.keys() & texts.keys()

    LOGGER.info(
        "Matched IDs: %d; image-only: %d; text-only: %d",
        len(matched),
        len(images.keys() - texts.keys()),
        len(texts.keys() - images.keys())
    )

    # Use a fixed random seed for reproducibility.
    rng = random.Random(config["random_seed"])

    selected = []

    for number in range(
        config["species_start"],
        config["species_end"] + 1
    ):

        # Sort the candidates before sampling.
        # This prevents ZIP file ordering from affecting the selection.
        candidates = sorted(
            pair_id for pair_id in matched
            if int(pair_id[0][:3]) == number
        )

        # A species number should identify only one species folder.
        if len({pair_id[0] for pair_id in candidates}) > 1:
            raise ValueError(
                f"Conflicting species names for {number:03d}"
            )

        count = config["images_per_species"]

        # Stop rather than silently produce an unbalanced dataset.
        if len(candidates) < count:
            raise ValueError(
                f"Species {number:03d}: only "
                f"{len(candidates)} matched IDs; need {count}"
            )

        # Randomly select the required number without replacement.
        chosen = sorted(rng.sample(candidates, count))

        selected.extend(chosen)

        LOGGER.info(
            "%s: selected %d of %d matched IDs",
            chosen[0][0],
            count,
            len(candidates)
        )

    return selected


def object_key(modality, pair_id, member, config):
    """Create the destination object key."""

    species, _ = pair_id

    # Preserve the original filename.
    filename = PurePosixPath(member.filename).name

    # Include the dataset version to distinguish future datasets.
    return (
        f"{DESTINATION}/{modality}/{species}/"
        f"{config['dataset_version']}/{filename}"
    )


def head_if_exists(s3, key):
    """Return object information if the object already exists."""

    try:
        return s3.head_object(
            Bucket=BUCKET,
            Key=key
        )

    except ClientError as error:

        # Return None only when the object does not exist.
        if error.response["Error"]["Code"] in (
            "404", "NoSuchKey", "NotFound"
        ):
            return None

        # Do not hide connection or permission errors.
        raise


def save_selection_manifest(
    s3, selected, images, texts, config
):
    """Record the exact selection and prevent version conflicts."""

    records = []

    for pair_id in selected:

        species, stem = pair_id

        # Record the original source paths and destination keys.
        records.append({
            "pair_id": f"{species}/{stem}",
            "species": species,
            "image_archive": "images.zip",
            "image_member": images[pair_id].filename,
            "image_key": object_key(
                "images", pair_id, images[pair_id], config
            ),
            "text_archive": "text.zip",
            "text_member": texts[pair_id].filename,
            "text_key": object_key(
                "text", pair_id, texts[pair_id], config
            )
        })

    # Store both the configuration and the selected assets.
    manifest = {
        "configuration": config,
        "selected_count": len(records),
        "records": records
    }

    raw = json.dumps(
        manifest,
        indent=2,
        sort_keys=True
    ).encode("utf-8")

    # Store the manifest outside Temporal Landing so it is preserved.
    key = (
        f"manifests/huggingface_cub200/"
        f"{config['dataset_version']}/selection.json"
    )

    # Check whether this dataset version has already been defined.
    if head_if_exists(s3, key) is not None:

        body = s3.get_object(
            Bucket=BUCKET,
            Key=key
        )["Body"]

        try:
            previous = json.loads(body.read())
        finally:
            body.close()

        # A dataset version must not silently change its contents.
        if previous != manifest:
            raise ValueError(
                "Selection changed. Use a new dataset_version "
                "instead of overwriting it."
            )

        LOGGER.info("Reusing selection manifest: %s", key)

    else:

        s3.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=raw,
            ContentType="application/json"
        )

        LOGGER.info("Created selection manifest: %s", key)


def upload_asset(
    s3, archive, member, modality, pair_id, config
):
    """Upload original data without overwriting existing objects."""

    key = object_key(
        modality, pair_id, member, config
    )

    # Read one file at a time directly from the ZIP archive.
    # Do not extract the entire dataset to the local disk.
    raw = archive.read(member)

    # Store provenance information alongside each object.
    metadata = {
        "pair-id": "/".join(pair_id),
        "dataset-version": config["dataset_version"],
        "source-repo": config["hf_repo"],
        "source-revision": config["hf_revision"],
        "source-archive": (
            "images.zip" if modality == "images" else "text.zip"
        ),
        "source-member": member.filename,

        # Fingerprint of the original file contents.
        "sha256": hashlib.sha256(raw).hexdigest()
    }

    # Check whether the file already exists in Temporal Landing.
    existing = head_if_exists(s3, key)

    if existing is not None:

        # Check its size and previously recorded source metadata.
        # Stop if an object conflicts with the expected asset.
        if existing["ContentLength"] != len(raw) or any(
            existing.get("Metadata", {}).get(k) != v
            for k, v in metadata.items()
        ):
            raise ValueError(
                f"Existing object conflicts with source: {key}"
            )

        return "skipped"

    # Upload the original file without formatting or cleaning it.
    s3.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=raw,
        ContentType=(
            mimetypes.guess_type(key)[0]
            or "application/octet-stream"
        ),
        Metadata=metadata
    )

    return "uploaded"


def main():

    # Create a folder for the execution logs.
    LOG_DIR.mkdir(exist_ok=True)

    # Display logs in the terminal and save them to a file.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                LOG_DIR / "ingest_huggingface.log",
                encoding="utf-8"
            )
        ]
    )

    # Load the dataset configuration.
    config = load_config()

    # Reuse the common MinIO connection.
    s3 = get_minio_client()

    # Verify access before downloading the dataset.
    s3.head_bucket(Bucket=BUCKET)

    LOGGER.info(
        "Connected to MinIO; dataset version: %s",
        config["dataset_version"]
    )

    # Download the two original source archives.
    image_zip = download_archive(config, "images.zip")
    text_zip = download_archive(config, "text.zip")

    counts = Counter()

    with zipfile.ZipFile(image_zip) as image_archive, \
            zipfile.ZipFile(text_zip) as text_archive:

        # Build an index of the available image and text identifiers.
        images = index_archive(
            image_archive,
            {".jpg", ".jpeg", ".png"},
            config
        )

        texts = index_archive(
            text_archive,
            {".txt"},
            config
        )

        # Select matching source assets for every requested species.
        selected = select_pairs(
            images, texts, config
        )

        # Record the exact selection before uploading any assets.
        save_selection_manifest(
            s3, selected, images, texts, config
        )

        # Upload the corresponding image and text for each identifier.
        for position, pair_id in enumerate(selected, 1):

            for archive, index, modality in (
                (image_archive, images, "images"),
                (text_archive, texts, "text")
            ):

                status = upload_asset(
                    s3,
                    archive,
                    index[pair_id],
                    modality,
                    pair_id,
                    config
                )

                counts[(modality, status)] += 1

            # Report progress every 100 matched identifiers.
            if position % 100 == 0 or position == len(selected):
                LOGGER.info(
                    "Processed %d/%d matched IDs",
                    position,
                    len(selected)
                )

    # Print the final ingestion summary.
    LOGGER.info(
        "Image files uploaded: %d; skipped: %d",
        counts[("images", "uploaded")],
        counts[("images", "skipped")]
    )

    LOGGER.info(
        "Text files uploaded: %d; skipped: %d",
        counts[("text", "uploaded")],
        counts[("text", "skipped")]
    )

    LOGGER.info(
        "Ingestion completed: %d matched IDs",
        len(selected)
    )


if __name__ == "__main__":

    try:
        main()

    except Exception:

        # Record unexpected errors and stop the script.
        LOGGER.exception("Ingestion failed")

        raise SystemExit(1)