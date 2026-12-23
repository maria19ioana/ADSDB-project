"""Export the verified dataset to a portable ZIP for local or Colab training.

The --verify option checks the package offline using only the standard library.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED

SUBSETS = ("train_original", "train_derivatives", "validation", "test")
SOURCE_FILES = {
    "splits": "dataset_splits.json",
    "augmentation": "augmented_training_{version}.json",
    "review": "augmentation_review_results_{version}.json"
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")


def file_digest(path):
    """Hash the archive in chunks instead of loading it into memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def counts(rows):
    return {"images": len(rows), "caption_pairs": sum(len(r["captions"]) for r in rows)}


def build_release(split, augmented, review, refs):
    """Build the portable index without modifying captions or splitting again."""
    version = split["dataset_version"]
    aug_version = augmented["augmentation_version"]
    if (not re.fullmatch(r"v[1-9][0-9]*", version)
            or not re.fullmatch(r"a[1-9][0-9]*", aug_version)):
        raise ValueError("Invalid dataset or augmentation version")
    if (augmented["dataset_version"] != version
            or review["dataset_version"] != version
            or review["augmentation_version"] != aug_version
            or augmented["source_splits"] != refs["splits"]
            or review["source_splits"] != refs["splits"]
            or review["source_augmented"] != refs["augmentation"]
            or augmented["model_configuration"] != split["model_configuration"]
            or split["source_bucket"] != "trustedzone"
            or augmented["source_bucket"] != "trainingdatazone"):
        raise ValueError("Source manifests do not belong to the same dataset")

    # Respect the final visual review: changed/uncertain derivatives are excluded.
    reviews = {r["augmented_pair_id"]: r["decision"] for r in review["reviews"]}
    derivative_ids = {r["pair_id"] for r in augmented["records"]}
    excluded = {pid for pid, d in reviews.items() if d in ("changed", "uncertain")}
    if (len(reviews) != len(review["reviews"])
            or len(derivative_ids) != len(augmented["records"])
            or not reviews.keys() <= derivative_ids
            or any(d not in ("preserved", "changed", "uncertain") for d in reviews.values())
            or sorted(excluded) != sorted(review["excluded_augmented_pair_ids"])):
        raise ValueError("Invalid augmentation review decisions")

    original = split["splits"]
    groups = {
        "train_original": original["train"]["records"],
        "train_derivatives": [r for r in augmented["records"] if r["pair_id"] not in excluded],
        "validation": original["validation"]["records"],
        "test": original["test"]["records"]
    }
    parents = {r["pair_id"]: r for r in groups["train_original"]}
    seen_ids, seen_captions, seen_assets = set(), set(), set()
    group_splits, pixel_splits = {}, {}
    portable = {}

    for subset in SUBSETS:
        rows = []
        derivative = subset == "train_derivatives"
        actual_split = "train" if subset.startswith("train_") else subset
        for row in sorted(groups[subset], key=lambda r: r["pair_id"]):
            pid = row["pair_id"]
            if pid in seen_ids or not row["captions"] or len(row["captions"]) != row["caption_count"]:
                raise ValueError(f"Invalid image ID or caption count: {pid}")
            if group_splits.setdefault(row["split_group_id"], actual_split) != actual_split:
                raise ValueError(f"Duplicate group crosses splits: {pid}")
            if pixel_splits.setdefault(row["pixel_hash"], actual_split) != actual_split:
                raise ValueError(f"Exact image crosses splits: {pid}")
            if derivative:
                parent = parents.get(row["source_pair_id"])
                if (parent is None or row["split"] != "train"
                        or row["species"] != parent["species"]
                        or row["split_group_id"] != parent["split_group_id"]
                        or row["image_bucket"] != "trainingdatazone"):
                    raise ValueError(f"Derivative has an invalid training parent: {pid}")
            for caption in row["captions"]:
                cid = caption["caption_id"]
                if (cid in seen_captions
                        or cid != digest((pid + "\0" + caption["caption"]).encode("utf-8"))):
                    raise ValueError(f"Duplicate or changed caption ID: {cid}")
                if not 2 < caption["token_count"] <= split["model_configuration"]["context_length"]:
                    raise ValueError(f"Invalid token count: {cid}")
                seen_captions.add(cid)

            # A hashed filename avoids collisions and works on Windows and Linux.
            extension = ".png" if derivative else ".jpg"
            image_path = "images/" + digest(pid.encode("utf-8")) + extension
            bucket = augmented["source_bucket"] if derivative else split["source_bucket"]
            asset = (bucket, row["image_key"])
            if asset in seen_assets:
                raise ValueError(f"Repeated storage reference: {asset}")
            seen_assets.add(asset)
            seen_ids.add(pid)
            rows.append({
                **row, "split": actual_split, "image_bucket": bucket,
                "image_path": image_path, "is_augmented": derivative,
                "source_pair_id": row["source_pair_id"] if derivative else pid,
                "augmentation_review_status": reviews.get(pid, "not_reviewed") if derivative else None
            })
        portable[subset] = rows

    summary = {name: counts(rows) for name, rows in portable.items()}
    for name in ("train", "validation", "test"):
        key = "train_original" if name == "train" else name
        if summary[key] != {"images": original[name]["image_groups"],
                            "caption_pairs": original[name]["caption_pairs"]}:
            raise ValueError(f"Original split counts changed: {name}")
    summary["train_with_augmentation"] = counts(portable["train_original"] + portable["train_derivatives"])
    summary["all_exported"] = counts([row for rows in portable.values() for row in rows])
    rs = review["summary"]
    if (summary["train_derivatives"] != {"images": rs["eligible_augmented_images"],
                                        "caption_pairs": rs["eligible_augmented_caption_pairs"]}
            or summary["train_with_augmentation"] != {"images": rs["final_training_images"],
                                                      "caption_pairs": rs["final_training_caption_pairs"]}):
        raise ValueError("Export counts disagree with final eligibility")

    return {
        "schema_version": 1, "artifact_type": "portable_clip_dataset",
        "dataset_version": version, "augmentation_version": aug_version,
        "model_configuration": split["model_configuration"],
        "split_configuration": split["configuration"], "source_manifests": refs,
        "training_variants": {"original": ["train_original"],
                              "augmented": ["train_original", "train_derivatives"]},
        "summary": summary, "splits": portable
    }


def source_path(name, aug_version):
    return "source_manifests/" + SOURCE_FILES[name].format(version=aug_version)


def verify_archive(path, expected=None):
    """Verify source manifests, image checksums and the complete exported index."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate files inside the archive")
        dataset = json.loads(archive.read("dataset.json"))
        refs = dataset["source_manifests"]
        aug_version = dataset["augmentation_version"]
        manifests = {}
        expected_names = {"dataset.json"}
        for name in SOURCE_FILES:
            member = source_path(name, aug_version)
            raw = archive.read(member)
            if digest(raw) != refs[name]["sha256"]:
                raise ValueError(f"Source manifest checksum mismatch: {member}")
            manifests[name] = json.loads(raw)
            expected_names.add(member)
        rebuilt = build_release(manifests["splits"], manifests["augmentation"],
                                manifests["review"], refs)
        if dataset != rebuilt or (expected is not None and dataset != expected):
            raise ValueError("Archive index is inconsistent with the validated dataset")
        # Read each image once; ZIP CRC and SHA-256 detect corrupted files.
        for rows in dataset["splits"].values():
            for row in rows:
                member = row["image_path"]
                if digest(archive.read(member)) != row["image_sha256"]:
                    raise ValueError(f"Image checksum mismatch: {row['pair_id']}")
                expected_names.add(member)
        if set(names) != expected_names:
            raise ValueError("Unexpected or missing files inside the archive")
    return dataset


def write_member(archive, name, raw, compress=False):
    """Use fixed ZIP metadata so builds do not depend on clock time."""
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    info.compress_type = ZIP_DEFLATED if compress else ZIP_STORED
    archive.writestr(info, raw)


def export_archive(s3, path, dataset, source_bytes, logger, read_object):
    """Write a temporary ZIP; publish only after every check passes."""
    if path.exists():
        verify_archive(path, expected=dataset)
        logger.info("Archive status: Already exists (verified)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".zip.part")
    if temp.exists():
        raise FileExistsError(f"Temporary export exists: {temp}. Remove it only if no export is running.")
    # Exclusive creation prevents simultaneous exports using the same temporary file.
    archive = ZipFile(temp, "x", allowZip64=True)
    try:
        with archive:
            write_member(archive, "dataset.json", json_bytes(dataset), compress=True)
            for name in SOURCE_FILES:
                write_member(archive, source_path(name, dataset["augmentation_version"]),
                             source_bytes[name], compress=True)
            total = dataset["summary"]["all_exported"]["images"]
            index = 0
            for subset in SUBSETS:
                for row in dataset["splits"][subset]:
                    raw, response = read_object(s3, row["image_bucket"], row["image_key"])
                    checksum = row["image_sha256"]
                    expected_type = "image/png" if row["is_augmented"] else "image/jpeg"
                    if (digest(raw) != checksum
                            or response.get("Metadata", {}).get("sha256") != checksum
                            or response.get("ContentType") != expected_type):
                        raise ValueError(f"MinIO image changed: {row['pair_id']}")
                    # JPEG and PNG are already compressed; retain their exact bytes.
                    write_member(archive, row["image_path"], raw)
                    index += 1
                    if index % 100 == 0 or index == total:
                        logger.info("Exported %d/%d images", index, total)
        verify_archive(temp, expected=dataset)
        if path.exists():
            raise FileExistsError(f"Archive already exists: {path}")
        temp.rename(path)
        logger.info("Archive status: Created")
    finally:
        if temp.exists():
            temp.unlink()


def print_summary(dataset, path, output):
    for name, result in dataset["summary"].items():
        output(f"{name}: {result['images']} images; {result['caption_pairs']} caption pairs")
    output(f"Archive: {path}")
    output(f"Archive size: {path.stat().st_size / (1024 ** 2):.2f} MiB")
    output(f"Archive SHA-256: {file_digest(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Override the default dataset_exports directory")
    parser.add_argument("--verify", type=Path, metavar="ZIP", help="Verify an exported ZIP without MinIO")
    args = parser.parse_args()

    # Colab verification uses only standard Python, not the local MinIO modules.
    if args.verify:
        dataset = verify_archive(args.verify)
        print("Archive status: Verified")
        print_summary(dataset, args.verify, print)
        return

    from training_data_zone.training_data_zone import (
        PROJECT_DIR, get_minio_client, configure_logging, load_config, read_object
    )
    from training_data_zone.finalize_pairs import load_verified
    from training_data_zone.augment_training_data import load_augmentation_config
    from training_data_zone.prepare_augmentation_review import load_augmentation
    from training_data_zone.validate_augmentation_review import load_review_plan, select_eligible

    logger = configure_logging("export_training_dataset")
    config = load_config()
    settings = load_augmentation_config()
    version = config["dataset_version"]
    aug_version = settings["augmentation_version"]
    s3 = get_minio_client()

    # Reuse the existing validations before exporting any images.
    augmented, aug_ref, split_ref = load_augmentation(s3, config, settings)
    split, ref = load_verified(s3, version, "dataset_splits.json", "grouped_stratified_dataset_splits")
    if ref != split_ref:
        raise ValueError("Split manifest changed")
    plan, plan_ref = load_review_plan(s3, config, settings, augmented, aug_ref, split_ref)
    review, review_ref = load_verified(s3, version, f"augmentation_review_results_{aug_version}.json",
                                      "augmentation_visual_review_results")
    if (review["source_review_plan"] != plan_ref
            or review["policy"] != {"excluded_review_decisions": ["changed", "uncertain"],
                                    "unreviewed": "eligible_under_automatic_safeguards"}):
        raise ValueError("Final review plan or policy changed")
    # Check that the stored manual decisions match the approved review cases.
    cases = plan["cases"]
    if len(cases) != len(review["reviews"]):
        raise ValueError("Incomplete visual review")
    for case, row in zip(cases, review["reviews"]):
        if ({k: v for k, v in row.items() if k not in ("decision", "notes")} != case
                or row["decision"] not in ("preserved", "changed", "uncertain")
                or (row["decision"] != "preserved" and not row["notes"].strip())):
            raise ValueError("Review decision metadata changed")
    excluded, summary = select_eligible(augmented, review["reviews"])
    if excluded != review["excluded_derivatives"] or summary != review["summary"]:
        raise ValueError("Final review eligibility changed")

    refs = {"splits": split_ref, "augmentation": aug_ref, "review": review_ref}
    dataset = build_release(split, augmented, review, refs)
    # Copy the exact bytes of all three source manifests.
    source_bytes = {}
    for name, ref in refs.items():
        raw, _ = read_object(s3, ref["bucket"], ref["key"])
        if digest(raw) != ref["sha256"]:
            raise ValueError(f"Source manifest changed: {name}")
        source_bytes[name] = raw

    directory = args.output_dir or PROJECT_DIR / "dataset_exports"
    path = directory / f"cub200_{version}_{aug_version}.zip"
    export_archive(s3, path, dataset, source_bytes, logger, read_object)
    print_summary(dataset, path, logger.info)


if __name__ == "__main__":
    main()
