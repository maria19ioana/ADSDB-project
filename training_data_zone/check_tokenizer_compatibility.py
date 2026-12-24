"""Measure caption lengths using the selected CLIP tokenizer."""

import csv
import json
import re
from collections import Counter
from importlib.metadata import version as package_version
from math import ceil
from statistics import mean, median

from transformers import AutoConfig, AutoTokenizer

from training_data_zone.training_data_zone import (
    PROJECT_DIR,
    TRAINING_BUCKET,
    get_minio_client,
    configure_logging,
    load_config,
    load_candidate_manifest,
    manifest_key,
    sha256,
    save_manifest
)

# Number of captions processed together.
BATCH_SIZE = 256


def load_tokenizer(logger):

    """Load only the model configuration and tokenizer, not the weights."""

    # Read the shared model settings from the project root.
    raw = (PROJECT_DIR / "model_config.json").read_bytes()

    settings = json.loads(raw)

    model_id = settings["model_id"]
    revision = settings["model_revision"]

    # Require a specific model version for reproducibility.
    # A branch such as "main" may change in the future.
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "model_revision must be a full Hugging Face commit hash"
        )

    # Download the model configuration without loading model weights.
    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision
    )

    # Verify that the actual model matches our configuration.
    if (
        config.model_type != "clip"
        or config.text_config.max_position_embeddings
        != settings["context_length"]
        or config.vision_config.image_size
        != settings["image_size"]
        or config.projection_dim
        != settings["embedding_dimension"]
    ):
        raise ValueError(
            "Model configuration does not match the checkpoint"
        )

    # Load the tokenizer from the same model revision.
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        use_fast=True
    )

    # Ensure that the fast tokenizer implementation is used.
    if not tokenizer.is_fast:
        raise ValueError("Expected a fast CLIP tokenizer")

    # Read the model's actual maximum text sequence length.
    limit = config.text_config.max_position_embeddings

    # Count the special tokens automatically added by the tokenizer.
    special_count = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    # Verify that the tokenizer is compatible with the model.
    if (
        tokenizer.model_max_length != limit
        or special_count != 2
    ):
        raise ValueError(
            "Unexpected CLIP tokenizer context or special tokens"
        )

    # Record the exact configuration, tokenizer and software versions.
    # This allows other team members to reproduce the same results.
    information = {
        "configuration": settings,

        "configuration_sha256": sha256(
            json.dumps(
                settings,
                sort_keys=True,
                separators=(",", ":")
            ).encode("utf-8")
        ),

        "tokenizer_class": type(tokenizer).__name__,

        "tokenizer_sha256": sha256(
            tokenizer.backend_tokenizer.to_str().encode("utf-8")
        ),

        "transformers_version": package_version("transformers"),

        "tokenizers_version": package_version("tokenizers"),

        "context_length": limit,

        "special_tokens": special_count,

        "maximum_content_tokens": limit - special_count
    }

    logger.info("Model: %s", model_id)

    logger.info("Revision: %s", revision)

    logger.info("Context length: %d", limit)

    logger.info(
        "Transformers version: %s",
        information["transformers_version"]
    )

    logger.info(
        "Tokenizers version: %s",
        information["tokenizers_version"]
    )

    return tokenizer, information


def inspect_captions(candidate, tokenizer, information, logger):

    """Measure each individual caption without padding or truncation."""

    # Extract the individual captions from the candidate manifest.
    # Preserve the relationship between each caption and its image.
    captions = [
        {
            "pair_id": group["pair_id"],
            "species": group["species"],
            "caption_id": row["caption_id"],
            "caption": row["caption"]
        }

        for group in sorted(
            candidate["records"],
            key=lambda row: row["pair_id"]
        )

        for row in group["captions"]
    ]

    limit = information["context_length"]

    special_count = information["special_tokens"]

    results = []

    # Process captions in small batches to limit memory consumption.
    for start in range(0, len(captions), BATCH_SIZE):

        batch = captions[start:start + BATCH_SIZE]

        # Tokenize the complete captions.
        #
        # padding=False avoids adding unnecessary padding tokens.
        # truncation=False preserves the original sequence length.
        # add_special_tokens=True includes the start and end tokens.
        #
        # Length warnings are handled explicitly below.
        encoded = tokenizer(
            [row["caption"] for row in batch],
            add_special_tokens=True,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )["input_ids"]

        # Verify that every caption in the batch was tokenized.
        if len(encoded) != len(batch):
            raise ValueError(
                "Tokenizer returned an unexpected number of captions"
            )

        for row, tokens in zip(batch, encoded):

            length = len(tokens)

            if length < special_count:
                raise ValueError(
                    "Tokenizer returned an invalid token sequence"
                )

            # Identify captions that contain no content tokens.
            if length == special_count:

                status = "empty_after_tokenization"

            # Identify captions exceeding the model's context limit.
            elif length > limit:

                status = "over_limit"

            # Otherwise, the caption fits within the model's limit.
            else:

                status = "compatible"

            # Record the results without changing the original caption.
            results.append({
                "pair_id": row["pair_id"],

                "species": row["species"],

                "caption_id": row["caption_id"],

                "token_count": length,

                "content_token_count": length - special_count,

                "excess_tokens": max(0, length - limit),

                "status": status
            })

        # Log progress approximately every 2,560 captions.
        if (
            len(results) % (BATCH_SIZE * 10) == 0
            or len(results) == len(captions)
        ):
            logger.info(
                "Checked %d/%d captions",
                len(results),
                len(captions)
            )

    # Ensure that all candidate captions were checked.
    if (
        not results
        or len(results) != candidate["caption_pairs"]
    ):
        raise ValueError(
            "Not all candidate captions were checked"
        )

    return results


def summarize(results):

    """Calculate descriptive statistics and compatibility counts."""

    # Collect and sort the measured token lengths.
    lengths = sorted(
        row["token_count"] for row in results
    )

    # Count the number of captions in each compatibility category.
    counts = Counter(
        row["status"] for row in results
    )

    return {
        "caption_pairs_checked": len(results),

        "compatible": counts["compatible"],

        "over_limit": counts["over_limit"],

        "empty_after_tokenization":
            counts["empty_after_tokenization"],

        "compatibility_percentage": round(
            100 * counts["compatible"] / len(results),
            2
        ),

        "min_tokens": lengths[0],

        "max_tokens": lengths[-1],

        "mean_tokens": round(mean(lengths), 2),

        "median_tokens": median(lengths),

        # Calculate the 95th percentile using the nearest-rank method.
        "p95_tokens": lengths[
            ceil(0.95 * len(lengths)) - 1
        ]
    }


def write_csv(path, rows, fields):

    """Write a CSV report, including its header when there are no rows."""

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(rows)


def export_reports(
    candidate, results, summary, information, directory
):

    """Export token lengths, compatibility warnings and statistics."""

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "pair_id",
        "species",
        "caption_id",
        "token_count",
        "content_token_count",
        "excess_tokens",
        "status"
    ]

    # Store the individual token measurements for every caption.
    write_csv(
        directory / "tokenizer_profiles.csv",
        results,
        fields
    )

    # Build a dictionary linking each caption ID to its original text.
    text = {
        row["caption_id"]: row["caption"]

        for group in candidate["records"]

        for row in group["captions"]
    }

    # Include the original caption text in the warning report
    # to make problematic captions easier to investigate.
    warnings = [
        {
            **row,
            "caption": text[row["caption_id"]]
        }

        for row in results

        if row["status"] != "compatible"
    ]

    write_csv(
        directory / "tokenizer_warnings.csv",
        warnings,
        fields + ["caption"]
    )

    # Calculate the frequency of each token sequence length.
    frequencies = Counter(
        row["token_count"] for row in results
    )

    distribution = [
        {
            "token_count": length,
            "caption_count": count
        }

        for length, count in sorted(
            frequencies.items()
        )
    ]

    # Store the distribution for later visualization and analysis.
    write_csv(
        directory / "token_length_distribution.csv",
        distribution,
        ["token_count", "caption_count"]
    )

    # Generate a readable Markdown quality report.
    limit = information["context_length"]

    lines = [
        "# CLIP tokenizer compatibility",
        "",
        f"Model: {information['configuration']['model_id']}",

        f"Revision: {information['configuration']['model_revision']}",

        f"Maximum sequence length: {limit} tokens (including special tokens)",

        f"Transformers version: {information['transformers_version']}",

        f"Tokenizers version: {information['tokenizers_version']}",

        "",
        "| Metric | Value |",
        "|---|---:|"
    ]

    # Add the descriptive statistics to the report.
    for name, value in summary.items():

        lines.append(
            f"| {name} | {value} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        ""
    ])

    # Explain how incompatible captions may affect training.
    if summary["over_limit"]:

        lines.append(
            f"{summary['over_limit']} captions exceed the model's context limit "
            "and require a decision before training to avoid losing visual information."
        )

    else:

        lines.append(
            "No candidate caption exceeds the model's context limit."
        )

    if summary["empty_after_tokenization"]:

        lines.append(
            f"{summary['empty_after_tokenization']} captions contain no content "
            "tokens and must be investigated before training."
        )

    # Clarify the limitations of tokenizer compatibility checks.
    lines.extend([
        "",
        "Token length compatibility does not guarantee semantic correctness.",
        "No original captions were truncated, edited or removed."
    ])

    (directory / "tokenizer_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


def main():

    logger = configure_logging(
        "check_tokenizer_compatibility"
    )

    config = load_config()

    version = config["dataset_version"]

    s3 = get_minio_client()

    # Load the verified candidate image-caption manifest.
    # Manual review and tokenization are independent checks
    # performed on the same candidate dataset.
    candidate, source_key, source_hash = (
        load_candidate_manifest(s3, config)
    )

    # Load the selected CLIP tokenizer.
    tokenizer, information = load_tokenizer(logger)

    # Measure the token length of every candidate caption.
    results = inspect_captions(
        candidate,
        tokenizer,
        information,
        logger
    )

    # Calculate the overall compatibility statistics.
    summary = summarize(results)

    # Create a manifest containing the compatibility results.
    # Store source lineage and model information for reproducibility.
    manifest = {
        "dataset_version": version,

        "schema_version": 1,

        "artifact_type": "tokenizer_compatibility",

        "source_candidate": {
            "bucket": TRAINING_BUCKET,
            "key": source_key,
            "sha256": source_hash
        },

        "tokenizer": information,

        "policy": {
            "padding": False,
            "truncation": False,
            "add_special_tokens": True,
            "action": "flag_only",
            "p95_method": "nearest_rank"
        },

        "summary": summary,

        "records": results
    }

    # Save the results permanently in the Training Data Zone.
    key = manifest_key(
        version,
        "tokenizer_compatibility.json"
    )

    already_exists, checksum = save_manifest(
        s3,
        key,
        manifest
    )

    # Locate the local quality report directory.
    directory = (
        PROJECT_DIR
        / "quality_reports"
        / version
        / "training_data"
    )

    # Generate the local reports.
    export_reports(
        candidate,
        results,
        summary,
        information,
        directory
    )

    # Display the final statistics.
    for name, value in summary.items():

        logger.info(
            "%s: %s",
            name,
            value
        )

    logger.info(
        "Manifest status: %s",
        "Already exists (verified)"
        if already_exists else "Created"
    )

    logger.info(
        "Manifest SHA-256: %s",
        checksum
    )

    logger.info(
        "Quality reports: %s",
        directory
    )


if __name__ == "__main__":
    main()