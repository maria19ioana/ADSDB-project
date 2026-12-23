"""Generate controlled image variants from the training subset only."""

import csv
import json
import re
import zlib
from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, ImageEnhance, ImageStat, __version__ as pillow_version

from training_data_zone.training_data_zone import (
    PROJECT_DIR, SOURCE, TRAINING_BUCKET, TRUSTED_BUCKET,
    get_minio_client, configure_logging, load_config,
    manifest_key, read_object, exists, sha256, save_manifest
)
from training_data_zone.finalize_pairs import load_verified
from training_data_zone.split_dataset import (
    SPLITS, load_eligible, split_settings, create_splits, validate_splits
)

# Conservative caption safeguards: a match anywhere in the group blocks
# the corresponding transform. These are heuristics, not semantic proof.
DIRECTION_WORDS = re.compile(
    r"\b(?:left(?:ward[s]?)?|right(?:ward[s]?)?|"
    r"clockwise|counterclockwise|anticlockwise|east(?:ward[s]?)?|west(?:ward[s]?)?)\b",
    re.IGNORECASE
)
BRIGHTNESS_WORDS = re.compile(
    r"\b(?:dark\w*|light\w*|bright\w*|pale\w*|dull\w*|dim\w*|"
    r"shadow\w*|sun\w*|shiny|glossy|gleam\w*)\b",
    re.IGNORECASE
)


def load_augmentation_config():
    """Read the settings from the root configuration file."""
    settings = json.loads(
        (PROJECT_DIR / "augmentation_config.json").read_text(encoding="utf-8")
    )

    if not re.fullmatch(r"a[1-9][0-9]*", settings["augmentation_version"]):
        raise ValueError("Use an augmentation version such as a1")

    for name in ("horizontal_flip", "brightness_adjustment"):
        if type(settings[name]) is not bool:
            raise ValueError(f"{name} must be true or false")

    factors = settings["brightness_factors"]
    if (
        not isinstance(factors, list) or not factors
        or any(type(f) not in (int, float) or not 0.95 <= f <= 1.05 or f == 1
               for f in factors)
    ):
        raise ValueError("Brightness factors must be within 5% of the original")

    limit = settings["max_new_clipped_fraction"]
    if type(limit) not in (int, float) or not 0 <= limit <= 0.005:
        raise ValueError("Maximum new clipped fraction must be between 0 and 0.005")

    if not (settings["horizontal_flip"] or settings["brightness_adjustment"]):
        raise ValueError("Enable at least one augmentation technique")

    return settings


def load_splits(s3, config):
    """Verify the split manifest against the eligible dataset and configuration."""
    version = config["dataset_version"]
    split, reference = load_verified(
        s3, version, "dataset_splits.json", "grouped_stratified_dataset_splits"
    )
    eligible, eligible_ref, candidate = load_eligible(s3, config)
    ratios, seed = split_settings(config)

    expected_config = {
        "random_seed": seed,
        **{f"{name}_ratio": float(ratio) for name, ratio in zip(SPLITS, ratios)}
    }

    if (
        split["source_eligible"] != eligible_ref
        or split["source_bucket"] != TRUSTED_BUCKET
        or split["configuration"] != expected_config
        or split["model_configuration"] != eligible["model_configuration"]
        or set(split["splits"]) != set(SPLITS)
    ):
        raise ValueError("Split manifest lineage or configuration mismatch")

    # Reconstruct the deterministic assignments, not new random splits.
    expected, coverage = create_splits(candidate, eligible, ratios, seed)
    actual = {name: split["splits"][name]["records"] for name in SPLITS}
    validate_splits(actual, eligible)

    if expected != actual or coverage != split["species_coverage"]:
        raise ValueError("Split assignments changed")

    for name, rows in actual.items():
        subset = split["splits"][name]
        if (
            subset["image_groups"] != len(rows)
            or subset["caption_pairs"] != sum(r["caption_count"] for r in rows)
        ):
            raise ValueError(f"Incorrect split counts: {name}")

    return split, reference


def pixel_hash(image):
    """Use the same decoded RGB-pixel hash as the Trusted Zone."""
    width, height = image.size
    return sha256(width.to_bytes(8, "big") + height.to_bytes(8, "big") + image.tobytes())


def read_original(s3, group):
    """Read a training image, verifying its bytes and decoded pixels."""
    raw, response = read_object(s3, TRUSTED_BUCKET, group["image_key"])
    if (
        sha256(raw) != group["image_sha256"]
        or response.get("Metadata", {}).get("sha256") != group["image_sha256"]
        or response.get("ContentType") != "image/jpeg"
    ):
        raise ValueError(f"Trusted image changed: {group['image_key']}")

    with Image.open(BytesIO(raw)) as image:
        image.load()
        if (
            image.format != "JPEG" or image.mode != "RGB"
            or image.getexif().get(274, 1) != 1
            or pixel_hash(image) != group["pixel_hash"]
        ):
            raise ValueError(f"Unexpected image content: {group['pair_id']}")
        return image.copy()


def caption_blockers(group, pattern):
    """Find captions that could lose their meaning under a transformation."""
    return [
        row["caption_id"] for row in group["captions"]
        if pattern.search(row["caption"])
    ]


def brightness_factor(seed, pair_id, factors):
    """Choose one factor reproducibly, independently of image processing order."""
    digest = sha256(f"{seed}\0{pair_id}\0brightness".encode("utf-8"))
    return factors[int(digest, 16) % len(factors)]


def image_statistics(image):
    """Measure visual characteristics without resizing the image."""
    stats = ImageStat.Stat(image.convert("L"))
    return {
        "width": image.width, "height": image.height,
        "mean_brightness": round(stats.mean[0], 4),
        "contrast_std": round(stats.stddev[0], 4)
    }


def encode_png(image):
    """Store generated RGB pixels losslessly, without inherited EXIF metadata."""
    clean = Image.frombytes("RGB", image.size, image.tobytes())
    buffer = BytesIO()
    clean.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def store_image(s3, key, raw, metadata):
    """Save an augmented image once and verify existing assets on reruns."""
    already_exists = exists(s3, TRAINING_BUCKET, key)

    if not already_exists:
        s3.put_object(
            Bucket=TRAINING_BUCKET, Key=key, Body=raw,
            ContentType="image/png", Metadata=metadata
        )

    stored, response = read_object(s3, TRAINING_BUCKET, key)
    if (
        stored != raw
        or response.get("ContentType") != "image/png"
        or any(response.get("Metadata", {}).get(k) != v for k, v in metadata.items())
    ):
        raise ValueError(f"Augmented asset conflict: {key}")

    return already_exists


def generate(s3, split, plan_ref, settings, seed, logger):
    """Generate at most one flip and one brightness variant per training image."""
    version = split["dataset_version"]
    aug_version = settings["augmentation_version"]
    originals = split["splits"]["train"]["records"]

    # Compare against every original subset by hash, not by opening evaluation
    # images. Reject exact duplicates of originals or earlier generated images.
    seen_pixels = {
        row["pixel_hash"]: row["pair_id"]
        for subset in split["splits"].values()
        for row in subset["records"]
    }

    records, decisions = [], []
    created, verified = 0, 0
    original_counts = Counter()
    enabled = [
        name for name in ("horizontal_flip", "brightness_adjustment")
        if settings[name]
    ]

    for index, group in enumerate(sorted(originals, key=lambda g: g["pair_id"]), 1):
        parent_id = group["pair_id"]
        image = read_original(s3, group)
        before = image_statistics(image)
        original_counts[group["species"]] += 1

        # Each transform uses the original image, not another synthetic variant.
        for transform in enabled:
            result = {
                "parent_pair_id": parent_id, "species": group["species"],
                "transform": transform, "factor": None,
                "status": None, "reason": None,
                "blocking_caption_ids": [], "new_clipped_fraction": None
            }

            blockers = caption_blockers(
                group, DIRECTION_WORDS if transform == "horizontal_flip"
                else BRIGHTNESS_WORDS
            )
            if blockers:
                result.update(status="skipped", reason="caption_safeguard",
                              blocking_caption_ids=blockers)
                decisions.append(result)
                continue

            if transform == "horizontal_flip":
                augmented = ImageOps.mirror(image)
            else:
                factor = brightness_factor(seed, parent_id, settings["brightness_factors"])
                result["factor"] = factor
                augmented = ImageEnhance.Brightness(image).enhance(factor)

                # Measure the fraction of RGB channel values newly clipped
                # to black or white. Existing extremes are not counted again.
                source = np.asarray(image)
                output = np.asarray(augmented)
                clipped = ((output == 0) & (source != 0)) | (
                    (output == 255) & (source != 255)
                )
                fraction = float(clipped.mean())
                result["new_clipped_fraction"] = round(fraction, 8)
                if fraction > settings["max_new_clipped_fraction"]:
                    result.update(status="skipped", reason="excessive_clipping")
                    decisions.append(result)
                    continue

            if augmented.size != image.size or augmented.mode != "RGB":
                raise ValueError("Unexpected augmentation dimensions or format")

            pixels = pixel_hash(augmented)
            if pixels in seen_pixels:
                result.update(status="skipped", reason="exact_pixel_duplicate",
                              duplicate_of=seen_pixels[pixels])
                decisions.append(result)
                continue

            # The derivative ID depends on the versioned plan and parent ID.
            identifier = sha256(
                f"{plan_ref['sha256']}\0{parent_id}\0{transform}".encode("utf-8")
            )
            pair_id = f"{parent_id}__aug_{aug_version}_{transform}"
            key = f"augmented/{SOURCE}/{version}/{aug_version}/{group['species']}/{identifier}.png"
            raw = encode_png(augmented)
            digest = sha256(raw)

            # Confirm lossless round-trip and pixel integrity before publishing.
            with Image.open(BytesIO(raw)) as decoded:
                decoded.load()
                if decoded.format != "PNG" or pixel_hash(decoded) != pixels:
                    raise ValueError("Generated PNG verification failed")

            metadata = {
                "dataset-version": version,
                "augmentation-version": aug_version,
                "augmentation-plan-sha256": plan_ref["sha256"],
                "parent-image-sha256": group["image_sha256"],
                "sha256": digest,
                "pixel-sha256": pixels,
                "transform": transform
            }
            if store_image(s3, key, raw, metadata):
                verified += 1
            else:
                created += 1

            # Preserve text verbatim, but assign new image-caption pair IDs.
            captions = [
                {
                    **caption,
                    "source_caption_id": caption["caption_id"],
                    "caption_id": sha256((pair_id + "\0" + caption["caption"]).encode("utf-8"))
                }
                for caption in group["captions"]
            ]
            records.append({
                "pair_id": pair_id, "species": group["species"],
                "split": "train", "split_group_id": group["split_group_id"],
                "source_pair_id": parent_id,
                "parent_image": {
                    "bucket": TRUSTED_BUCKET, "key": group["image_key"],
                    "sha256": group["image_sha256"], "pixel_hash": group["pixel_hash"]
                },
                "image_bucket": TRAINING_BUCKET, "image_key": key,
                "image_sha256": digest, "pixel_hash": pixels,
                "image_format": "PNG", "size_bytes": len(raw),
                "transform": transform, "brightness_factor": result["factor"],
                "new_clipped_fraction": result["new_clipped_fraction"],
                "before": before, "after": image_statistics(augmented),
                "semantic_quality_status": "inherited_caption_heuristic_not_reverified",
                "caption_count": len(captions), "captions": captions
            })
            seen_pixels[pixels] = pair_id
            result.update(status="generated", augmented_pair_id=pair_id)
            decisions.append(result)

        if index % 100 == 0 or index == len(originals):
            logger.info("Processed training images: %d/%d", index, len(originals))

    if not records:
        raise ValueError("No eligible augmented images were generated")

    # Validate that every attempted transformation has an explicit outcome.
    if len(decisions) != len(originals) * len(enabled):
        raise ValueError("Missing augmentation decisions")

    return records, decisions, original_counts, created, verified


def export_reports(manifest, directory):
    """Export a before/after summary and an inspectable transformation audit."""
    directory.mkdir(parents=True, exist_ok=True)
    records = manifest["records"]

    with (directory / "augmentation_decisions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        fields = [
            "parent_pair_id", "species", "transform", "factor",
            "status", "reason", "blocking_caption_ids",
            "new_clipped_fraction", "duplicate_of", "augmented_pair_id"
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in manifest["decisions"]:
            writer.writerow({**row, "blocking_caption_ids": ";".join(row["blocking_caption_ids"])})

    with (directory / "augmentation_image_profiles.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "parent_pair_id", "pair_id", "species", "transform", "brightness_factor",
            "width", "height", "brightness_before", "brightness_after",
            "contrast_before", "contrast_after", "size_bytes"
        ])
        for row in records:
            writer.writerow([
                row["source_pair_id"], row["pair_id"], row["species"],
                row["transform"], row["brightness_factor"],
                row["after"]["width"], row["after"]["height"],
                row["before"]["mean_brightness"], row["after"]["mean_brightness"],
                row["before"]["contrast_std"], row["after"]["contrast_std"], row["size_bytes"]
            ])

    with (directory / "augmentation_species_coverage.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        fields = ["species", "original_images", "augmented_images", "total_images", "added_caption_pairs"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest["species_coverage"])

    lines = ["# Training augmentation summary", ""]
    lines.extend(f"- **{k}**: {v}" for k, v in manifest["summary"].items())
    lines.extend([
        "", "## Interpretation", "",
        "- Original images and captions remain unchanged.",
        "- Both image transformations are restricted to training images.",
        "- Direction and brightness keywords block potentially inconsistent transformations.",
        "- Exact pixel collisions with any original or generated image are rejected.",
        "- All published augmented images retain parent lineage and unchanged captions.",
        "- Keyword safeguards are heuristic. Visual review is required to assess their limitations.",
        "- Augmented versions are correlated with their parent images, not new independent observations.",
        "- Check species coverage: conditional exclusions may create unequal augmentation rates.",
        "- Keep validation and test unchanged. Avoid parent and derivative as independent negatives in a contrastive batch."
    ])
    (directory / "augmentation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    logger = configure_logging("augment_training_data")
    config = load_config()
    settings = load_augmentation_config()
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]
    s3 = get_minio_client()
    split, source = load_splits(s3, config)

    # Publish an immutable plan before generating images. If interrupted,
    # rerunning the same plan safely verifies and resumes existing objects.
    plan = {
        "dataset_version": version, "schema_version": 1,
        "artifact_type": "training_augmentation_plan",
        "source_splits": source, "configuration": settings,
        "random_seed": config["random_seed"], "algorithm": "controlled_image_augmentation_v1",
        "direction_pattern": DIRECTION_WORDS.pattern,
        "brightness_pattern": BRIGHTNESS_WORDS.pattern,
        "software": {"pillow": pillow_version, "numpy": np.__version__, "zlib": zlib.ZLIB_RUNTIME_VERSION}
    }
    plan_key = manifest_key(version, f"augmentation_plan_{aug_version}.json")
    _, plan_digest = save_manifest(s3, plan_key, plan)
    plan_ref = {"bucket": TRAINING_BUCKET, "key": plan_key, "sha256": plan_digest}

    records, decisions, original_counts, created, verified = generate(
        s3, split, plan_ref, settings, config["random_seed"], logger
    )

    # Keep one unique ID per new image-caption pair, separate from originals.
    original_ids = {
        cap["caption_id"] for subset in split["splits"].values()
        for group in subset["records"] for cap in group["captions"]
    }
    derivative_ids = [cap["caption_id"] for row in records for cap in row["captions"]]
    if len(set(derivative_ids)) != len(derivative_ids) or original_ids.intersection(derivative_ids):
        raise ValueError("Augmented caption ID collision")

    counts = Counter(row["species"] for row in records)
    added = Counter()
    for row in records:
        added[row["species"]] += row["caption_count"]

    coverage = [
        {"species": species, "original_images": n, "augmented_images": counts[species],
         "total_images": n + counts[species], "added_caption_pairs": added[species]}
        for species, n in sorted(original_counts.items())
    ]
    baseline = split["splits"]["train"]
    unique_parents = len({row["source_pair_id"] for row in records})
    summary = {
        "original_training_images": baseline["image_groups"],
        "original_training_caption_pairs": baseline["caption_pairs"],
        "attempted_transformations": len(decisions),
        "generated_images": len(records),
        "generated_caption_pairs": len(derivative_ids),
        "training_images_after_augmentation": baseline["image_groups"] + len(records),
        "training_caption_pairs_after_augmentation": baseline["caption_pairs"] + len(derivative_ids),
        "parents_with_augmentation": unique_parents,
        "parents_without_augmentation": baseline["image_groups"] - unique_parents,
        "images_by_transform": dict(Counter(row["transform"] for row in records)),
        "skipped_reasons": dict(Counter(row["reason"] for row in decisions if row["status"] == "skipped")),
        "skipped_by_transform": dict(Counter(row["transform"] for row in decisions if row["status"] == "skipped")),
        "min_augmented_per_species": min(counts[s] for s in original_counts),
        "max_augmented_per_species": max(counts[s] for s in original_counts),
        "new_storage_bytes": sum(row["size_bytes"] for row in records)
    }

    manifest = {
        "dataset_version": version, "schema_version": 1,
        "artifact_type": "augmented_training_image_caption_pairs",
        "augmentation_version": aug_version, "source_splits": source,
        "source_plan": plan_ref, "source_bucket": TRAINING_BUCKET,
        "model_configuration": split["model_configuration"],
        "summary": summary, "species_coverage": coverage,
        "records": records, "decisions": decisions
    }
    key = manifest_key(version, f"augmented_training_{aug_version}.json")
    already_exists, digest = save_manifest(s3, key, manifest)
    directory = PROJECT_DIR / "quality_reports" / version / "training_data" / f"augmentation_{aug_version}"
    export_reports(manifest, directory)

    for name, value in summary.items():
        logger.info("%s: %s", name, value)
    logger.info("Images newly uploaded: %d; existing verified: %d", created, verified)
    logger.info("Manifest status: %s", "Already exists (verified)" if already_exists else "Created")
    logger.info("Manifest: %s/%s", TRAINING_BUCKET, key)
    logger.info("Manifest SHA-256: %s", digest)
    logger.info("Reports: %s", directory)


if __name__ == "__main__":
    main()
