"""Create deterministic, species-stratified, group-aware dataset splits."""

import csv
import json
import random
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache

from training_data_zone.training_data_zone import (
    PROJECT_DIR, TRAINING_BUCKET, get_minio_client,
    configure_logging, load_config, load_candidate_manifest,
    manifest_key, save_manifest
)
from training_data_zone.finalize_pairs import (
    load_verified, validate_reviews, validate_tokens, finalize
)
from training_data_zone.validate_pair_review import load_review_plan

SPLITS = ("train", "validation", "test")


def load_eligible(s3, config):
    """Check that the eligible dataset still agrees with its source audits."""
    version = config["dataset_version"]
    candidate, key, digest = load_candidate_manifest(s3, config)
    source = {"bucket": TRAINING_BUCKET, "key": key, "sha256": digest}

    eligible, reference = load_verified(
        s3, version, "eligible_pairs.json", "eligible_image_caption_pairs"
    )
    plan, plan_key, plan_hash = load_review_plan(
        s3, config, candidate, key, digest
    )
    review, review_ref = load_verified(
        s3, version, "pair_review_results.json", "manual_pair_review_results"
    )
    audit, audit_ref = load_verified(
        s3, version, "tokenizer_compatibility.json", "tokenizer_compatibility"
    )

    # Do not silently use results created from another version of the data.
    if (
        eligible["source_candidate"] != source
        or eligible["source_review_results"] != review_ref
        or eligible["source_tokenizer_results"] != audit_ref
        or review["source_candidate"] != source
        or audit["source_candidate"] != source
        or review["source_plan"] != {
            "bucket": TRAINING_BUCKET, "key": plan_key, "sha256": plan_hash
        }
        or review["source_screening"] != plan["source_screening"]
        or eligible["model_configuration"] != audit["tokenizer"]["configuration"]
        or eligible["source_bucket"] != candidate["source_bucket"]
        or review["candidate_caption_pairs"] != candidate["caption_pairs"]
    ):
        raise ValueError("Eligible dataset lineage mismatch")

    # Reconstruct the previous selection from saved results (no model inference).
    decisions = validate_reviews(plan, review)
    tokens = validate_tokens(candidate, audit)
    expected = finalize(candidate, decisions, tokens, review)
    actual = (
        eligible["records"], eligible["excluded_captions"],
        eligible["excluded_image_groups"], eligible["duplicate_constraints"],
        eligible["summary"]
    )
    if expected != actual:
        raise ValueError("Eligible dataset differs from the verified selection")

    return eligible, reference, candidate


def split_settings(config):
    """Read and validate the ratios and seed from the configuration file."""
    ratios = tuple(Decimal(str(config[f"{name}_ratio"])) for name in SPLITS)
    if any(not r.is_finite() or r <= 0 for r in ratios) or sum(ratios) != 1:
        raise ValueError("All split ratios must be positive and sum to 1")
    if type(config["random_seed"]) is not int:
        raise ValueError("random_seed must be an integer")
    return ratios, config["random_seed"]


def target_counts(count, ratios):
    """Round proportional targets while preserving the total number of images."""
    exact = [count * ratio for ratio in ratios]
    targets = [int(value) for value in exact]

    # Assign remaining images to the largest fractional remainders.
    order = sorted(range(3), key=lambda i: (-(exact[i] - targets[i]), i))
    for i in order[:count - sum(targets)]:
        targets[i] += 1

    if min(targets) == 0:
        raise ValueError("Insufficient eligible images for three non-empty splits")

    return tuple(targets)


def build_components(candidate, eligible):
    """Join duplicate links into groups, even if a connecting image was excluded."""
    original = {row["pair_id"]: row for row in candidate["records"]}
    parent = {pid: pid for pid in original}

    def find(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            # Use a stable group identifier independent of edge order.
            parent[max(a, b)] = min(a, b)

    for edge in eligible["duplicate_constraints"]:
        union(edge["left_pair_id"], edge["right_pair_id"])

    # Also protect against identical image bytes or decoded pixels.
    for field in ("image_sha256", "pixel_hash"):
        seen = {}
        for pid, row in original.items():
            value = row.get(field)
            if value:
                if value in seen:
                    union(pid, seen[value])
                else:
                    seen[value] = pid

    components = defaultdict(list)
    for row in eligible["records"]:
        components[find(row["pair_id"])].append(row)

    # Each connected group must be assigned as one unit.
    by_species = defaultdict(list)
    for gid, rows in sorted(components.items()):
        species = {row["species"] for row in rows}
        if len(species) != 1:
            raise ValueError(f"Cross-species duplicate group needs review: {gid}")
        by_species[next(iter(species))].append(
            (gid, sorted(rows, key=lambda row: row["pair_id"]))
        )

    return by_species


def allocate_species(components, targets, rng):
    """Assign indivisible image groups without exceeding the exact targets."""
    # Sort before shuffling so storage order cannot affect the result.
    components = sorted(components, key=lambda item: item[0])
    rng.shuffle(components)

    # Place larger groups first, then fill remaining spaces with single images.
    multi = sorted(
        [item for item in components if len(item[1]) > 1],
        key=lambda item: -len(item[1])
    )
    single = [item for item in components if len(item[1]) == 1]

    # Randomize the preferred split order for each duplicate group.
    preferences = [rng.sample(range(3), 3) for _ in multi]

    @lru_cache(maxsize=None)
    def place(index, remaining):
        if index == len(multi):
            return () if sum(remaining) == len(single) else None

        size = len(multi[index][1])
        for i in preferences[index]:
            if remaining[i] >= size:
                capacity = list(remaining)
                capacity[i] -= size
                rest = place(index + 1, tuple(capacity))
                if rest is not None:
                    return (i,) + rest
        return None

    placements = place(0, targets)
    if placements is None:
        raise ValueError("Exact species targets cannot respect duplicate groups")

    result = {name: [] for name in SPLITS}
    remaining = list(targets)

    def add(index, component):
        gid, rows = component
        for row in rows:
            result[SPLITS[index]].append({**row, "split_group_id": gid})
        remaining[index] -= len(rows)

    for index, component in zip(placements, multi):
        add(index, component)

    # Single images can fill any remaining positions.
    for component in single:
        index = next(i for i, count in enumerate(remaining) if count > 0)
        add(index, component)

    if any(remaining):
        raise ValueError("Split allocation did not meet the targets")

    return result


def create_splits(candidate, eligible, ratios, seed):
    """Apply the same deterministic splitting policy to every species."""
    by_species = build_components(candidate, eligible)
    expected_species = {row["species"] for row in candidate["records"]}
    if set(by_species) != expected_species:
        raise ValueError("A candidate species has no eligible image")

    rng = random.Random(seed)
    splits = {name: [] for name in SPLITS}
    coverage = []

    for species, components in sorted(by_species.items()):
        count = sum(len(rows) for _, rows in components)
        targets = target_counts(count, ratios)
        assigned = allocate_species(components, targets, rng)

        for name, target in zip(SPLITS, targets):
            rows = assigned[name]
            if len(rows) != target:
                raise ValueError(f"Incorrect species target: {species}/{name}")
            splits[name].extend(rows)
            coverage.append({
                "species": species, "split": name,
                "image_target": target, "image_groups": len(rows),
                "caption_pairs": sum(row["caption_count"] for row in rows)
            })

    for rows in splits.values():
        rows.sort(key=lambda row: row["pair_id"])

    return splits, coverage


def validate_splits(splits, eligible):
    """Guarantee full coverage and disjoint images, captions and duplicate groups."""
    expected = {row["pair_id"]: row for row in eligible["records"]}
    seen_images = set()
    seen_captions = set()
    group_splits = {}
    image_splits = {}

    for name, rows in splits.items():
        for row in rows:
            pid = row["pair_id"]
            original = {k: v for k, v in row.items() if k != "split_group_id"}
            if pid in seen_images or expected.get(pid) != original:
                raise ValueError(f"Duplicate or changed image group: {pid}")
            seen_images.add(pid)
            image_splits[pid] = name

            gid = row["split_group_id"]
            if group_splits.setdefault(gid, name) != name:
                raise ValueError(f"Duplicate group crosses splits: {gid}")

            for caption in row["captions"]:
                cid = caption["caption_id"]
                if cid in seen_captions:
                    raise ValueError(f"Caption ID crosses or repeats in a split: {cid}")
                seen_captions.add(cid)

    if seen_images != set(expected):
        raise ValueError("Not every eligible image was assigned")
    if len(seen_captions) != eligible["summary"]["eligible_caption_pairs"]:
        raise ValueError("Not every eligible caption was assigned")

    for edge in eligible["duplicate_constraints"]:
        a = image_splits.get(edge["left_pair_id"])
        b = image_splits.get(edge["right_pair_id"])
        if a is not None and b is not None and a != b:
            raise ValueError("A reviewed duplicate pair crosses splits")


def caption_overlaps(splits):
    """Measure exact repeated wording without confusing it with image leakage."""
    counts = defaultdict(Counter)
    for name, rows in splits.items():
        for row in rows:
            for caption in row["captions"]:
                counts[caption["caption"]][name] += 1

    overlap = []
    for caption, values in sorted(counts.items()):
        if len(values) > 1:
            overlap.append({
                "caption": caption,
                **{name: values[name] for name in SPLITS}
            })

    return overlap


def pairwise_overlaps(overlap):
    # A phrase shared by all three subsets contributes to all three comparisons.
    return {
        f"{left}_{right}": sum(
            bool(row[left] and row[right]) for row in overlap
        )
        for i, left in enumerate(SPLITS)
        for right in SPLITS[i + 1:]
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_reports(manifest, overlap, directory):
    """Write inspectable assignments, coverage and repeated-caption statistics."""
    directory.mkdir(parents=True, exist_ok=True)
    assignments = []
    for name, subset in manifest["splits"].items():
        for row in subset["records"]:
            assignments.append({
                "pair_id": row["pair_id"], "species": row["species"],
                "split_group_id": row["split_group_id"], "split": name,
                "caption_count": row["caption_count"]
            })

    write_csv(directory / "split_assignments.csv", assignments,
              ["pair_id", "species", "split_group_id", "split", "caption_count"])
    write_csv(directory / "split_species_coverage.csv", manifest["species_coverage"],
              ["species", "split", "image_target", "image_groups", "caption_pairs"])
    write_csv(directory / "repeated_caption_overlap.csv", overlap,
              ["caption", *SPLITS])

    lines = [
        "# Dataset split summary", "",
        f"Seed: {manifest['configuration']['random_seed']}", "",
        "| Split | Images | Captions |",
        "|---|---:|---:|"
    ]
    for name, subset in manifest["splits"].items():
        lines.append(f"| {name} | {subset['image_groups']} | {subset['caption_pairs']} |")

    lines.extend([
        "", "## Verification", "",
        "- All eligible images and caption IDs assigned exactly once.",
        "- No recognized duplicate group crosses subsets.",
        "- Species image targets achieved exactly.",
        f"- Exact caption strings appearing in multiple splits: {len(overlap)}.",
        f"- Pairwise shared strings: {manifest['pairwise_exact_caption_overlap']}.",
        "- Repeated wording can describe different images; this is a measured ambiguity, not proof of image leakage.",
        "- The split cannot rule out undetected near duplicates or pretraining overlap.",
        "- Validation and test assets must not be augmented or used to fit model weights."
    ])
    (directory / "split_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main():
    logger = configure_logging("split_dataset")
    config = load_config()
    version = config["dataset_version"]
    ratios, seed = split_settings(config)
    s3 = get_minio_client()

    eligible, source, candidate = load_eligible(s3, config)
    splits, coverage = create_splits(candidate, eligible, ratios, seed)
    validate_splits(splits, eligible)
    overlap = caption_overlaps(splits)

    # Store all three subsets in one manifest to avoid inconsistent split versions.
    manifest = {
        "dataset_version": version,
        "schema_version": 1,
        "artifact_type": "grouped_stratified_dataset_splits",
        "source_eligible": source,
        "source_bucket": eligible["source_bucket"],
        "model_configuration": eligible["model_configuration"],
        "configuration": {
            "random_seed": seed,
            **{f"{name}_ratio": float(ratio) for name, ratio in zip(SPLITS, ratios)}
        },
        "policy": {
            "unit": "image_group",
            "stratification": "species",
            "duplicate_grouping": "connected_components",
            "rounding": "largest_remainder",
            "allocation": "seeded_group_allocation_v1",
            "repeated_caption_policy": "retain_and_measure_exact_overlap"
        },
        "species_coverage": coverage,
        "cross_split_exact_caption_strings": len(overlap),
        "pairwise_exact_caption_overlap": pairwise_overlaps(overlap),
        "splits": {
            name: {
                "image_groups": len(rows),
                "caption_pairs": sum(row["caption_count"] for row in rows),
                "records": rows
            }
            for name, rows in splits.items()
        }
    }

    output_key = manifest_key(version, "dataset_splits.json")
    already_exists, digest = save_manifest(s3, output_key, manifest)

    directory = PROJECT_DIR / "quality_reports" / version / "training_data"
    export_reports(manifest, overlap, directory)

    for name, subset in manifest["splits"].items():
        logger.info("%s: %d images; %d caption pairs", name,
                    subset["image_groups"], subset["caption_pairs"])
    logger.info("Species: %d", len({row["species"] for row in coverage}))
    logger.info("Exact caption strings shared across splits: %d", len(overlap))
    logger.info("Pairwise exact-caption overlap: %s", pairwise_overlaps(overlap))
    logger.info("Image, caption ID and duplicate-group checks passed")
    logger.info("Manifest status: %s", "Already exists (verified)" if already_exists else "Created")
    logger.info("Manifest: %s/%s", TRAINING_BUCKET, output_key)
    logger.info("Manifest SHA-256: %s", digest)


if __name__ == "__main__":
    main()
