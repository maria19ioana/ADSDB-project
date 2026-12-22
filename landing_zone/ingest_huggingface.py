"""Ingest candidate CUB-200 images and texts into the Landing Zone."""

import hashlib
import json
import logging
import re
import zipfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download

from minio_client import get_minio_client


# Locate the project root independently of the working directory.
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load the dataset configuration.
CONFIG_FILE = PROJECT_DIR / "dataset_config.json"

# Landing Zone storage configuration.
BUCKET = "landingzone"
DESTINATION = "temporal_landing"

# Local directory used to cache the downloaded archives.
DOWNLOAD_DIR = PROJECT_DIR / "hf_downloads"

# Directory used to store ingestion logs.
LOG_DIR = PROJECT_DIR / "logs" / "landing_zone"

# Supported file extensions for each data format.
SUPPORTED_EXTENSIONS = {
    "images": {
        ".jpg", ".jpeg", ".png", ".webp",
        ".bmp", ".tif", ".tiff", ".heic", ".heif"
    },
    "text": {".txt"}
}

logger = logging.getLogger(__name__)


def load_config():
    """Read the dataset configuration from the JSON file."""

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    # Check that the selected species range is valid.
    start = config["species_start"]
    end = config["species_end"]

    if not 1 <= start <= end <= 200:
        raise ValueError("Invalid CUB-200 species range")

    # Require a fixed dataset revision for reproducibility.
    if not re.fullmatch(r"[a-fA-F0-9]{40}", config["hf_revision"]):
        raise ValueError("A valid dataset commit hash is required")

    return config


def setup_logging():
    """Record ingestion messages in the console and a log file."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Give every execution a separate log file.
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    log_file = LOG_DIR / f"ingest_huggingface_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler()
        ]
    )


def get_species_folder(zip_path, selected_species):
    """Find the selected species folder inside an archive path."""

    # ZIP and MinIO paths use forward slashes.
    parts = PurePosixPath(zip_path).parts

    for index, part in enumerate(parts):

        # Species folders start with a three-digit identifier.
        match = re.fullmatch(r"(\d{3})\.(.+)", part)

        if match:
            species_id = int(match.group(1))

            # Check whether this species belongs to our selection.
            if species_id in selected_species:
                return index, species_id

    return None


def get_existing_object(s3, key):
    """Return object information if the file already exists."""

    try:
        return s3.head_object(
            Bucket=BUCKET,
            Key=key
        )

    except ClientError as error:

        code = error.response["Error"]["Code"]

        # A missing object can be uploaded safely.
        if code in ("404", "NoSuchKey", "NotFound"):
            return None

        # Do not hide connection or permission errors.
        raise


def upload_asset(s3, key, data, metadata):
    """Upload a new asset or skip an identical existing asset."""

    # Check whether the object is already in Temporal Landing.
    existing = get_existing_object(s3, key)

    if existing is not None:

        existing_metadata = existing.get("Metadata", {})

        # Verify that the existing object has the expected size
        # and the same recorded provenance and content hash.
        same_size = existing["ContentLength"] == len(data)

        same_metadata = all(
            existing_metadata.get(name) == value
            for name, value in metadata.items()
        )

        if same_size and same_metadata:

            logger.info("ALREADY EXISTS: %s", key)

            return "skipped"

        # Do not silently overwrite a different or unverified asset.
        raise RuntimeError(
            f"Existing object does not match the source: {key}"
        )

    # Store the original data without modifying its contents.
    s3.put_object(
        Bucket=BUCKET,
        Key=key,
        Body=data,
        Metadata=metadata
    )

    # Verify that the uploaded object has the expected size.
    result = s3.head_object(
        Bucket=BUCKET,
        Key=key
    )

    if result["ContentLength"] != len(data):
        raise RuntimeError(f"Upload size mismatch: {key}")

    logger.info("UPLOADED: %s", key)

    return "uploaded"


def process_archive(
    s3,
    config,
    archive_name,
    destination_folder,
    selected_species
):
    """Ingest all candidate assets for the selected species."""

    logger.info("Downloading archive: %s", archive_name)

    # Download a fixed version of the dataset.
    archive_path = hf_hub_download(
        repo_id=config["hf_repo"],
        repo_type="dataset",
        filename=archive_name,
        revision=config["hf_revision"],
        local_dir=str(DOWNLOAD_DIR)
    )

    logger.info("Archive available at: %s", archive_path)

    # Store ingestion outcomes and species coverage.
    counts = Counter()
    species_file_count = Counter()

    # Detect repeated destination keys within the archive.
    seen_keys = set()

    with zipfile.ZipFile(archive_path, "r") as archive:

        for member in archive.infolist():

            # Ignore folder entries.
            if member.is_dir():
                continue

            parts = PurePosixPath(member.filename).parts

            # Ignore unsafe or invalid archive paths.
            if ".." in parts:
                logger.warning(
                    "Invalid archive path: %s",
                    member.filename
                )
                continue

            # Ignore files that do not belong to selected species.
            species_info = get_species_folder(
                member.filename,
                selected_species
            )

            if species_info is None:
                continue

            species_index, species_id = species_info

            # Check the file extension for the current modality.
            extension = PurePosixPath(
                member.filename
            ).suffix.lower()

            if extension not in SUPPORTED_EXTENSIONS[destination_folder]:
                counts["unsupported"] += 1
                continue

            # Preserve the species folder and original filename.
            relative_path = "/".join(parts[species_index:])

            object_key = (
                f"{DESTINATION}/"
                f"{destination_folder}/"
                f"{relative_path}"
            )

            # Prevent different archive entries from using
            # the same destination key.
            if object_key in seen_keys:
                raise RuntimeError(
                    f"Duplicate archive object key: {object_key}"
                )

            seen_keys.add(object_key)

            # Read one file at a time without extracting the archive.
            data = archive.read(member)

            # Record provenance and the original content hash.
            metadata = {
                "source-repo": config["hf_repo"],
                "source-revision": config["hf_revision"],
                "source-archive": archive_name,
                "source-path": member.filename,
                "sha256": hashlib.sha256(data).hexdigest()
            }

            # Upload the asset or skip it if it already exists.
            status = upload_asset(
                s3,
                object_key,
                data,
                metadata
            )

            counts[status] += 1

            # Count both newly uploaded and existing assets.
            species_file_count[species_id] += 1

    # Report ingestion results for this modality.
    logger.info("Archive completed: %s", archive_name)
    logger.info("Uploaded files: %s", counts["uploaded"])
    logger.info("Already existing: %s", counts["skipped"])
    logger.info("Unsupported files: %s", counts["unsupported"])
    logger.info("Species found: %s", len(species_file_count))

    # Record the available candidate files for each species.
    for species_id in sorted(selected_species):

        logger.info(
            "Species %03d: %s candidate files",
            species_id,
            species_file_count[species_id]
        )

    return species_file_count


def main():
    """Execute ingestion for the image and text archives."""

    setup_logging()

    logger.info("Starting Hugging Face ingestion")

    config = load_config()

    # Obtain the species identifiers from the configuration.
    selected_species = set(
        range(
            config["species_start"],
            config["species_end"] + 1
        )
    )

    logger.info("Dataset source: %s", config["hf_repo"])
    logger.info("Source revision: %s", config["hf_revision"])
    logger.info("Selected species: %s", len(selected_species))

    # Connect to MinIO using the common connection function.
    s3 = get_minio_client()

    # Verify that the Landing Zone bucket is accessible.
    s3.head_bucket(Bucket=BUCKET)

    logger.info("Connected to MinIO successfully")

    try:

        # Ingest all available candidate images.
        image_counts = process_archive(
            s3,
            config,
            "images.zip",
            "images",
            selected_species
        )

        # Ingest all available candidate text files.
        text_counts = process_archive(
            s3,
            config,
            "text.zip",
            "text",
            selected_species
        )

        # Identify missing species separately for each modality.
        missing_images = selected_species - set(image_counts)
        missing_text = selected_species - set(text_counts)

        if missing_images or missing_text:

            logger.error(
                "Species missing images: %s",
                sorted(missing_images)
            )

            logger.error(
                "Species missing text: %s",
                sorted(missing_text)
            )

            raise RuntimeError("Incomplete species coverage")

        # Report the total number of candidate assets.
        logger.info(
            "Total candidate images: %s",
            sum(image_counts.values())
        )

        logger.info(
            "Total candidate text files: %s",
            sum(text_counts.values())
        )

        logger.info("All selected species found in both archives")

        logger.info("Hugging Face ingestion completed successfully")

    except Exception:

        # Record unexpected errors and stop the pipeline.
        logger.exception("Hugging Face ingestion failed")
        raise


if __name__ == "__main__":
    main()