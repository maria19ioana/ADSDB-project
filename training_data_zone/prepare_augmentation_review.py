"""Prepare a reproducible visual audit of original/augmented image pairs."""

import csv
import random
from collections import Counter
from html import escape
from io import BytesIO

from PIL import Image

from training_data_zone.training_data_zone import (
    PROJECT_DIR, TRAINING_BUCKET, TRUSTED_BUCKET,
    get_minio_client, configure_logging, load_config,
    manifest_key, read_object, save_manifest, sha256
)
from training_data_zone.finalize_pairs import load_verified
from training_data_zone.augment_training_data import (
    load_augmentation_config, load_splits, pixel_hash, caption_blockers,
    DIRECTION_WORDS, BRIGHTNESS_WORDS
)

# A small stratified audit, plus targeted examples with the most new clipping.
FLIP_SAMPLE = 12
BRIGHTNESS_SAMPLE_PER_FACTOR = 6
CLIPPING_SAMPLE_PER_FACTOR = 2


def load_augmentation(s3, config, settings):
    """Check that derivatives belong to the verified training split."""
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]

    split, split_ref = load_splits(s3, config)
    plan, plan_ref = load_verified(
        s3, version, f"augmentation_plan_{aug_version}.json",
        "training_augmentation_plan"
    )
    augmented, augmented_ref = load_verified(
        s3, version, f"augmented_training_{aug_version}.json",
        "augmented_training_image_caption_pairs"
    )

    if (
        plan["configuration"] != settings
        or plan["source_splits"] != split_ref
        or plan["random_seed"] != config["random_seed"]
        or augmented["source_splits"] != split_ref
        or augmented["source_plan"] != plan_ref
        or augmented["augmentation_version"] != aug_version
        or augmented["source_bucket"] != TRAINING_BUCKET
        or augmented["model_configuration"] != split["model_configuration"]
    ):
        raise ValueError("Augmentation lineage or configuration mismatch")

    parents = {row["pair_id"]: row for row in split["splits"]["train"]["records"]}
    original_pixels = {
        row["pixel_hash"] for subset in split["splits"].values()
        for row in subset["records"]
    }
    original_caption_ids = {
        cap["caption_id"] for subset in split["splits"].values()
        for row in subset["records"] for cap in row["captions"]
    }
    ids, pixels, caption_ids, derivative_keys = set(), set(), set(), set()
    enabled = {
        name for name in ("horizontal_flip", "brightness_adjustment")
        if settings[name]
    }
    generated = {}
    for row in augmented["records"]:
        # Validation and test images are not permitted as augmentation parents.
        parent = parents.get(row["source_pair_id"])
        if parent is None:
            raise ValueError("An augmented image does not have a training parent")

        pid = row["pair_id"]
        transform = row["transform"]
        if (
            pid in ids or row["pixel_hash"] in original_pixels
            or row["pixel_hash"] in pixels or row["image_key"] in derivative_keys
            or row["image_bucket"] != TRAINING_BUCKET
            or row["image_format"] != "PNG"
            or row["split"] != "train"
            or row["species"] != parent["species"]
            or row["split_group_id"] != parent["split_group_id"]
            or transform not in enabled
            or pid != f"{parent['pair_id']}__aug_{aug_version}_{transform}"
            or row["parent_image"] != {
                "bucket": TRUSTED_BUCKET, "key": parent["image_key"],
                "sha256": parent["image_sha256"], "pixel_hash": parent["pixel_hash"]
            }
            or row["before"]["width"] != row["after"]["width"]
            or row["before"]["height"] != row["after"]["height"]
        ):
            raise ValueError(f"Invalid augmented image: {pid}")

        expected = [
            {
                **cap, "source_caption_id": cap["caption_id"],
                "caption_id": sha256((pid + "\0" + cap["caption"]).encode("utf-8"))
            }
            for cap in parent["captions"]
        ]
        if row["captions"] != expected or row["caption_count"] != len(expected):
            raise ValueError(f"Caption lineage changed: {pid}")

        for cap in row["captions"]:
            cid = cap["caption_id"]
            if cid in original_caption_ids or cid in caption_ids:
                raise ValueError(f"Repeated caption ID: {cid}")
            caption_ids.add(cid)

        # Verify the caption safeguard for each generated transformation.
        if caption_blockers(
            parent, DIRECTION_WORDS if transform == "horizontal_flip" else BRIGHTNESS_WORDS
        ):
            raise ValueError(f"Caption safeguard violated: {pid}")

        if transform == "brightness_adjustment":
            if (
                row["brightness_factor"] not in settings["brightness_factors"]
                or not 0 <= row["new_clipped_fraction"] <= settings["max_new_clipped_fraction"]
            ):
                raise ValueError(f"Brightness safeguard violated: {pid}")
        elif row["brightness_factor"] is not None or row["new_clipped_fraction"] is not None:
            raise ValueError(f"Unexpected flip parameters: {pid}")

        ids.add(pid)
        pixels.add(row["pixel_hash"])
        derivative_keys.add(row["image_key"])
        pair = (parent["pair_id"], transform)
        if pair in generated:
            raise ValueError(f"Repeated transform: {pid}")
        generated[pair] = pid

    expected_attempts = {(pid, name) for pid in parents for name in enabled}
    attempts = set()
    for row in augmented["decisions"]:
        pair = (row["parent_pair_id"], row["transform"])
        if pair not in expected_attempts or pair in attempts:
            raise ValueError("Unexpected or duplicate augmentation decision")
        attempts.add(pair)
        if row["status"] == "generated":
            if generated.get(pair) != row["augmented_pair_id"]:
                raise ValueError("Generated decision does not match derivative")
        elif row["status"] != "skipped" or pair in generated or not row["reason"]:
            raise ValueError("Invalid skipped decision")

    if attempts != expected_attempts:
        raise ValueError("Incomplete transformation decisions")

    summary = augmented["summary"]
    if (
        len(ids) != summary["generated_images"]
        or len(caption_ids) != summary["generated_caption_pairs"]
        or len(attempts) != summary["attempted_transformations"]
        or len(parents) != summary["original_training_images"]
        or summary["original_training_caption_pairs"] != split["splits"]["train"]["caption_pairs"]
    ):
        raise ValueError("Augmentation summary counts do not match")

    return augmented, augmented_ref, split_ref


def select_cases(augmented, settings, seed):
    """Select random cases by transform and factor, plus clipping extremes."""
    rng = random.Random(seed)
    records = sorted(augmented["records"], key=lambda row: row["pair_id"])
    selected = []
    selected_ids = set()

    def add(rows, reason):
        for row in rows:
            selected.append((row, reason))
            selected_ids.add(row["pair_id"])

    flips = [row for row in records if row["transform"] == "horizontal_flip"]
    add(rng.sample(flips, min(FLIP_SAMPLE, len(flips))), "random_flip")

    for factor in sorted(set(settings["brightness_factors"])):
        group = [
            row for row in records
            if row["transform"] == "brightness_adjustment"
            and row["brightness_factor"] == factor
        ]
        add(rng.sample(group, min(BRIGHTNESS_SAMPLE_PER_FACTOR, len(group))),
            "random_brightness")
        # Sample additional accepted examples with greatest measured clipping.
        targeted = sorted(
            (row for row in group if row["pair_id"] not in selected_ids),
            key=lambda row: (-row["new_clipped_fraction"], row["pair_id"])
        )[:CLIPPING_SAMPLE_PER_FACTOR]
        add(targeted, "targeted_clipping")

    cases = []
    for index, (row, reason) in enumerate(selected, 1):
        cases.append({
            "review_id": f"A{index:03d}",
            "reason": reason, "transform": row["transform"],
            "brightness_factor": row["brightness_factor"],
            "new_clipped_fraction": row["new_clipped_fraction"],
            "species": row["species"], "parent_pair_id": row["source_pair_id"],
            "augmented_pair_id": row["pair_id"],
            "original_image": row["parent_image"],
            "augmented_image": {
                "bucket": row["image_bucket"], "key": row["image_key"],
                "sha256": row["image_sha256"], "pixel_hash": row["pixel_hash"]
            },
            "captions": [
                {"source_caption_id": cap["source_caption_id"], "caption": cap["caption"]}
                for cap in row["captions"]
            ]
        })

    if not cases:
        raise ValueError("No generated images available for review")
    return cases


def download_image(s3, ref, directory, extension):
    """Save unchanged image bytes after verifying object and pixel hashes."""
    raw, response = read_object(s3, ref["bucket"], ref["key"])
    if (
        sha256(raw) != ref["sha256"]
        or response.get("Metadata", {}).get("sha256") != ref["sha256"]
    ):
        raise ValueError(f"Image integrity mismatch: {ref['key']}")
    with Image.open(BytesIO(raw)) as image:
        image.load()
        expected_format = "JPEG" if extension == "jpg" else "PNG"
        if image.format != expected_format or image.mode != "RGB" or pixel_hash(image) != ref["pixel_hash"]:
            raise ValueError(f"Image pixel integrity mismatch: {ref['key']}")

    filename = ref["sha256"] + "." + extension
    (directory / filename).write_bytes(raw)
    return filename


def export_review(s3, cases, checksum, directory):
    """Create side-by-side image comparisons and a separate decision CSV."""
    directory.mkdir(parents=True, exist_ok=True)
    images = directory / "images"
    images.mkdir(exist_ok=True)

    page = ['''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Augmentation visual audit</title>
<style>
body{font-family:Arial,sans-serif;max-width:1050px;margin:32px auto;padding:0 20px;line-height:1.55}
section{border-bottom:1px solid #bbb;padding:24px 0}
.pair{display:flex;gap:14px;flex-wrap:wrap}
figure{margin:0;flex:1;min-width:240px;text-align:center}
img{max-width:100%;height:auto;max-height:380px;object-fit:contain}
figcaption{font-weight:bold;margin:6px 0}
small{color:#555} li{overflow-wrap:anywhere}
</style></head><body>
<h1>Training augmentation visual audit</h1>
<p>Compare the original and augmented images against all inherited captions.
Judge whether the transformation introduced a new semantic mismatch or damaged important visual information.
Do not mark an already incorrect original caption as newly incorrect because of augmentation; note it separately.
Enter one decision per image pair in the CSV: preserved, changed, or uncertain.
Provide a short note for changed or uncertain cases. Note any pre-existing caption concern too.</p>
''']
    csv_rows = []

    for row in cases:
        original = download_image(s3, row["original_image"], images, "jpg")
        augmented = download_image(s3, row["augmented_image"], images, "png")
        rid = row["review_id"]
        metadata = (
            f"{row['transform']} | {row['reason']} | "
            f"factor: {row['brightness_factor']} | newly clipped fraction: {row['new_clipped_fraction']}"
        )
        page.append(f"<section><h2>{escape(rid)} — {escape(row['species'])}</h2>")
        page.append(f"<p>{escape(metadata)}</p><small>{escape(row['parent_pair_id'])}</small>")
        page.append(
            f'<div class="pair"><figure><figcaption>Original</figcaption>'
            f'<img src="images/{original}" alt="Original {escape(rid)}"></figure>'
            f'<figure><figcaption>Augmented</figcaption>'
            f'<img src="images/{augmented}" alt="Augmented {escape(rid)}"></figure></div>'
        )
        page.append("<ul>")
        for cap in row["captions"]:
            page.append(f"<li>{escape(cap['caption'])}</li>")
        page.append("</ul></section>")

        csv_rows.append({
            "review_id": rid, "decision": "", "notes": "",
            "transform": row["transform"], "reason": row["reason"],
            "species": row["species"], "parent_pair_id": row["parent_pair_id"],
            "augmented_pair_id": row["augmented_pair_id"], "plan_sha256": checksum
        })

    page.append("</body></html>")
    (directory / "review.html").write_text("\n".join(page), encoding="utf-8")

    # Preserve decisions if the user reruns the review preparation script.
    csv_path = directory / "review_decisions.csv"
    if not csv_path.exists():
        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)


def main():
    logger = configure_logging("prepare_augmentation_review")
    config = load_config()
    settings = load_augmentation_config()
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]
    s3 = get_minio_client()

    augmented, source, split_ref = load_augmentation(s3, config, settings)
    cases = select_cases(augmented, settings, config["random_seed"])

    plan = {
        "dataset_version": version, "schema_version": 1,
        "artifact_type": "augmentation_visual_review_plan",
        "augmentation_version": aug_version,
        "source_augmented": source, "source_splits": split_ref,
        "random_seed": config["random_seed"],
        "sampling": {
            "random_flips": FLIP_SAMPLE,
            "random_brightness_per_factor": BRIGHTNESS_SAMPLE_PER_FACTOR,
            "targeted_clipping_per_factor": CLIPPING_SAMPLE_PER_FACTOR
        },
        "selection_counts": dict(Counter(row["reason"] for row in cases)),
        "cases": cases
    }
    key = manifest_key(version, f"augmentation_review_plan_{aug_version}.json")
    already_exists, checksum = save_manifest(s3, key, plan)

    directory = (
        PROJECT_DIR / "quality_reports" / version / "training_data"
        / f"augmentation_{aug_version}" / "manual_review"
    )
    export_review(s3, cases, checksum, directory)
    for reason, count in plan["selection_counts"].items():
        logger.info("%s: %d", reason, count)
    logger.info("Total image pairs for review: %d", len(cases))
    logger.info("Captions displayed: %d", sum(len(row["captions"]) for row in cases))
    logger.info("Manifest status: %s", "Already exists (verified)" if already_exists else "Created")
    logger.info("Review plan SHA-256: %s", checksum)
    logger.info("Open review.html in: %s", directory)


if __name__ == "__main__":
    main()
