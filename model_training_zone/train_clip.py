import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import peft
import torch
import torch.nn.functional as F
import tokenizers
import transformers
from peft import PeftModel
from transformers import CLIPModel, CLIPProcessor

from model_training_zone.batch_sampler import GroupAwareBatchSampler, normalize_caption
from model_training_zone.build_model import (
    load_clip_and_lora,
    load_clip_and_qlora,
    load_quantized_clip_base,
)
from model_training_zone.load_dataset import ZipImageReader, build_split_rows, load_verified_dataset


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_git_worktree_dirty(repo_root: Path) -> bool | None:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL
        )
        return bool(out.strip())
    except Exception:
        return None

# Use the unmodified checkpoint for E0, without trainable LoRA adapters.
def load_pretrained_baseline(model_id: str, revision: str):
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    model = CLIPModel.from_pretrained(model_id, revision=revision)
    for parameter in model.parameters():
        parameter.requires_grad = False
    total_params = sum(parameter.numel() for parameter in model.parameters())
    audit = {
        "total_params": total_params,
        "trainable_params": 0,
        "trainable_pct": 0.0,
        "target_module_count": 0,
    }
    return model, processor, audit


def configure_run_logger(run_dir: Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"train_clip.{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(run_dir / "training.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger

# Keep the earliest checkpoint with the highest predeclared validation metric.
def save_best_adapter_if_improved(model, adapter_dir: Path, step: int, metrics: dict,
                                  metric_name: str, best: dict | None):
    score = float(metrics[metric_name])
    if not math.isfinite(score):
        raise ValueError(f"Non-finite checkpoint selection metric: {metric_name}={score}")
    if best is not None and score <= best["score"]:
        return best, 0.0

    started = time.perf_counter()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    return {"step": step, "score": score, "validation_metrics": dict(metrics)}, time.perf_counter() - started


def scaled_optimizer_step_applied(scaler, optimizer, use_amp: bool) -> bool:
    """GradScaler lowers its scale when non-finite gradients skip an optimizer step."""
    scale_before = scaler.get_scale() if use_amp else None
    scaler.step(optimizer)
    scaler.update()
    return not use_amp or scaler.get_scale() >= scale_before


def assert_batch_valid(batch: list[dict], expected_split: str):
    assert len(batch) >= 2, "Batch must not be a singleton"
    gids = [r["split_group_id"] for r in batch]
    assert len(set(gids)) == len(gids), "Duplicate split_group_id in batch"
    caps = [normalize_caption(r["caption"]) for r in batch]
    assert len(set(caps)) == len(caps), "Duplicate normalized caption in batch"
    assert all(r["split"] == expected_split for r in batch), "Split leakage in batch"

# Select one caption per validation image and keep the batches fixed across checkpoints.
def build_fixed_validation_batches(dataset: dict, batch_size: int, seed: int) -> list[list[dict]]:
    rows_by_image = {}
    for row in build_split_rows(dataset, ["validation"]):
        rows_by_image.setdefault(row["pair_id"], []).append(row)

    selected_rows = []
    for pair_id in sorted(rows_by_image):
        choices = sorted(rows_by_image[pair_id], key=lambda row: row["caption_id"])
        selected_rows.append(random.Random(f"{seed}:{pair_id}").choice(choices))

    sampler = GroupAwareBatchSampler(
        selected_rows, batch_size=batch_size, seed=seed, drop_last=False
    )
    batches = [batch for batch in sampler if len(batch) >= 2]
    pairs_used = sum(len(batch) for batch in batches)
    if pairs_used < 0.9 * len(selected_rows):
        raise ValueError("Fixed validation batches cover fewer than 90% of validation images")
    return batches

# Mean in-batch CLIP loss on the same validation pairs at every checkpoint.
@torch.no_grad()
def evaluate_validation_loss(model, processor, reader, batches: list[list[dict]], device: str):
    model.eval()
    weighted_loss = 0.0
    pairs_used = 0
    for batch in batches:
        assert_batch_valid(batch, expected_split="validation")
        images = [reader.read_rgb(row["image_path"]) for row in batch]
        texts = [row["caption"] for row in batch]
        inputs = processor(
            text=texts, images=images, return_tensors="pt", padding=True, truncation=False
        ).to(device)
        loss = model(**inputs, return_loss=True).loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        weighted_loss += float(loss.item()) * len(batch)
        pairs_used += len(batch)

    return {
        "val_contrastive_loss": round(weighted_loss / pairs_used, 6),
        "val_loss_pairs": pairs_used,
        "val_loss_batches": len(batches),
    }


def _extract_projected_features(model, outputs, modality: str) -> torch.Tensor:
    if torch.is_tensor(outputs):
        return outputs
    if modality == "image" and hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
        return outputs.image_embeds
    if modality == "text" and hasattr(outputs, "text_embeds") and outputs.text_embeds is not None:
        return outputs.text_embeds

    pooled = getattr(outputs, "pooler_output", None)
    if pooled is None:
        raise TypeError(f"Unsupported {modality} feature output type: {type(outputs)}")
    # Transformers 5 returns the already projected embedding in pooler_output.
    # CLIP ViT-B/16 has a square text projection (512 -> 512), so dimensions
    # cannot tell whether applying text_projection again would be correct.
    return pooled


@torch.no_grad()
def evaluate_retrieval(
    model,
    processor,
    reader: ZipImageReader,
    groups: list[dict],
    device: str,
    batch_size: int = 64,
):
    model.eval()
    img_ids = [g["pair_id"] for g in groups]
    img_embeds = []
    for i in range(0, len(groups), batch_size):
        chunk = groups[i : i + batch_size]
        imgs = [reader.read_rgb(g["image_path"]) for g in chunk]
        inputs = processor(images=imgs, return_tensors="pt", padding=True).to(device)
        raw_feats = model.get_image_features(**inputs)
        feats = _extract_projected_features(model, raw_feats, "image")
        feats = F.normalize(feats.float(), dim=-1)
        img_embeds.append(feats.cpu())
    img_matrix = torch.cat(img_embeds, dim=0)

    cap_records = []
    for img_idx, g in enumerate(groups):
        for cap in g["captions"]:
            assert cap["token_count"] <= 77, f"Token length > 77: {cap['caption_id']}"
            cap_records.append((img_idx, cap["caption_id"], cap["caption"]))

    txt_embeds = []
    for i in range(0, len(cap_records), batch_size):
        chunk = [c[2] for c in cap_records[i : i + batch_size]]
        inputs = processor(text=chunk, return_tensors="pt", padding=True, truncation=False).to(device)
        raw_feats = model.get_text_features(**inputs)
        feats = _extract_projected_features(model, raw_feats, "text")
        feats = F.normalize(feats.float(), dim=-1)
        txt_embeds.append(feats.cpu())
    txt_matrix = torch.cat(txt_embeds, dim=0)

    # Text -> Image retrieval (each caption's ground truth is its parent image index)
    t2i_sims = txt_matrix @ img_matrix.T
    t2i_ranks = torch.argsort(t2i_sims, dim=1, descending=True)
    cap_owner = torch.tensor([c[0] for c in cap_records])
    t2i_r1 = float((t2i_ranks[:, :1] == cap_owner.unsqueeze(1)).any(dim=1).float().mean().item())
    t2i_r5 = float((t2i_ranks[:, :5] == cap_owner.unsqueeze(1)).any(dim=1).float().mean().item())
    t2i_r10 = float((t2i_ranks[:, :10] == cap_owner.unsqueeze(1)).any(dim=1).float().mean().item())

    # Image -> Text retrieval (hit if at least one caption of the image is in top K)
    i2t_sims = img_matrix @ txt_matrix.T
    i2t_ranks = torch.argsort(i2t_sims, dim=1, descending=True)
    img_to_caps = {idx: set() for idx in range(len(groups))}
    for cap_idx, (img_idx, _, _) in enumerate(cap_records):
        img_to_caps[img_idx].add(cap_idx)

    def img_recall(k: int) -> float:
        hits = 0
        for img_idx in range(len(groups)):
            top_k = set(i2t_ranks[img_idx, :k].tolist())
            if top_k & img_to_caps[img_idx]:
                hits += 1
        return hits / len(groups)

    i2t_r1 = img_recall(1)
    i2t_r5 = img_recall(5)
    i2t_r10 = img_recall(10)
    return {
        "num_images": len(groups),
        "num_captions": len(cap_records),
        "t2i_R@1": round(t2i_r1, 4),
        "t2i_R@5": round(t2i_r5, 4),
        "t2i_R@10": round(t2i_r10, 4),
        "i2t_R@1": round(i2t_r1, 4),
        "i2t_R@5": round(i2t_r5, 4),
        "i2t_R@10": round(i2t_r10, 4),
        "mean_R@1": round(0.5 * (t2i_r1 + i2t_r1), 4),
        "mean_R@5": round(0.5 * (t2i_r5 + i2t_r5), 4),
        "mean_R@10": round(0.5 * (t2i_r10 + i2t_r10), 4),
        "image_ids_count": len(img_ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["E0", "E1", "E2", "E3", "E4", "pilot"], required=True)
    parser.add_argument("--config", type=Path, default=Path("model_training_zone/training_config.json"))
    parser.add_argument("--archive", type=Path, help="Override local archive path")
    parser.add_argument("--output-root", type=Path, help="Override artifact runs root")
    parser.add_argument("--expected-sha256", type=str, default="")
    parser.add_argument("--updates", type=int, help="Effective optimizer updates; each run starts from the pretrained base")
    parser.add_argument("--seed", type=int, help="Override the training seed; validation caption selection stays fixed")
    parser.add_argument("--lora-r", type=int, help="Override LoRA rank (requires --lora-alpha)")
    parser.add_argument("--lora-alpha", type=int, help="Override LoRA alpha (requires --lora-r)")
    parser.add_argument("--run-id", type=str, default="run001")
    args = parser.parse_args()

    if (args.lora_r is None) != (args.lora_alpha is None):
        parser.error("--lora-r and --lora-alpha must be supplied together")
    if args.lora_r is not None and (args.lora_r <= 0 or args.lora_alpha <= 0):
        parser.error("LoRA rank and alpha must be positive")
    if args.experiment == "E0" and args.lora_r is not None:
        parser.error("E0 is an unadapted baseline and has no LoRA rank")
    if args.updates is not None and args.updates <= 0:
        parser.error("--updates must be positive")
    if args.experiment == "E0" and args.updates is not None:
        parser.error("E0 is an unadapted baseline and has no optimizer updates")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")

    repo_root = Path(__file__).resolve().parent.parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    exp_cfg = dict(cfg["experiment_defaults"])
    lora_cfg = dict(cfg["lora"])
    is_qlora = args.experiment in ("E3", "E4")
    qlora_cfg = dict(cfg["qlora"]) if is_qlora else None
    if args.lora_r is not None:
        lora_cfg["r"] = args.lora_r
        lora_cfg["lora_alpha"] = args.lora_alpha
    if args.updates is not None:
        exp_cfg["optimizer_updates"] = args.updates
    if args.seed is not None:
        exp_cfg["seed"] = args.seed
    if args.experiment == "E0":
        exp_cfg["optimizer_updates"] = 0

    seed = exp_cfg["seed"]
    validation_seed = exp_cfg["validation_seed"]
    set_all_seeds(seed)

    archive_path = args.archive or Path(cfg["paths"]["local_archive"])
    runs_root = args.output_root or Path(cfg["paths"]["drive_artifacts_root"])
    run_dir = runs_root / f"{args.experiment}_seed{seed}_{args.run_id}"
    if (run_dir / "run_manifest.json").exists():
        raise FileExistsError(f"Immutable run directory already completed: {run_dir}")

    logger = configure_run_logger(run_dir)
    expected_sha = args.expected_sha256.strip() or None
    dataset = load_verified_dataset(archive_path, expected_sha256=expected_sha)
    model_cfg = dataset["model_configuration"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and exp_cfg["precision"] == "fp16"
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    if args.experiment == "E0":
        model, processor, audit = load_pretrained_baseline(
            model_cfg["model_id"], model_cfg["model_revision"]
        )
    elif is_qlora:
        model, processor, audit = load_clip_and_qlora(
            model_cfg["model_id"], model_cfg["model_revision"], lora_cfg, qlora_cfg
        )
    else:
        model, processor, audit = load_clip_and_lora(
            model_cfg["model_id"], model_cfg["model_revision"], lora_cfg
        )
    if not is_qlora:
        model.to(device)

    reader = ZipImageReader(archive_path)
    val_groups = dataset["splits"]["validation"]
    fixed_val_batches = build_fixed_validation_batches(
        dataset, batch_size=exp_cfg["microbatch_size"], seed=validation_seed
    )
    val_batch_ids = [[row["caption_id"] for row in batch] for batch in fixed_val_batches]
    curve_rows = []
    start_time = time.perf_counter()
    pairs_exposed = 0
    unique_groups_seen = set()
    unique_captions_seen = set()
    optimizer_steps_done = 0
    initial_validation_seconds = 0.0
    periodic_validation_seconds = 0.0
    training_loop_seconds_including_validation = 0.0
    adapter_save_reload_seconds = 0.0
    checkpoint_save_seconds = 0.0
    checkpoint_reload_verification_seconds = 0.0
    peak_pre_reload_alloc_mib = 0.0
    peak_pre_reload_reserved_mib = 0.0
    skipped_optimizer_steps = 0
    optimizer_step_attempts = 0
    consecutive_skips = 0
    checkpoint_reload_validation_match = None
    best_checkpoint = None
    selection_metric = exp_cfg["primary_validation_metric"]
    adapter_dir = run_dir / "adapter"

    try:
        validation_started = time.perf_counter()
        val_metrics = evaluate_retrieval(model, processor, reader, val_groups, device)
        val_metrics.update(
            evaluate_validation_loss(model, processor, reader, fixed_val_batches, device)
        )
        if device == "cuda":
            torch.cuda.synchronize()
        initial_validation_seconds = time.perf_counter() - validation_started
        logger.info("Step 0 validation metrics: %s", val_metrics)
        curve_rows.append({
            "step": 0,
            "train_loss_mean_window": "",
            "window_updates": 0,
            **val_metrics,
        })

        if args.experiment != "E0":
            best_checkpoint, saved_seconds = save_best_adapter_if_improved(
                model, adapter_dir, 0, val_metrics, selection_metric, best_checkpoint
            )
            checkpoint_save_seconds += saved_seconds

        if args.experiment != "E0":
            subsets = (
                ["train_original"]
                if args.experiment in ("E1", "E3", "pilot")
                else ["train_original", "train_derivatives"]
            )
            train_rows = build_split_rows(dataset, subsets)
            sampler = GroupAwareBatchSampler(
                train_rows, batch_size=exp_cfg["microbatch_size"], seed=seed, drop_last=True
            )

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(
                trainable_params, lr=exp_cfg["learning_rate"], weight_decay=exp_cfg["weight_decay"]
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            target_updates = exp_cfg["optimizer_updates"]
            accum = exp_cfg["grad_accum_steps"]
            warmup_steps = max(1, int(exp_cfg["warmup_fraction"] * target_updates))

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            micro_in_step = 0
            window_loss_sum = 0.0
            window_updates = 0

            training_loop_started = time.perf_counter()
            while optimizer_steps_done < target_updates:
                for batch in sampler:
                    assert_batch_valid(batch, expected_split="train")
                    for r in batch:
                        assert r["token_count"] <= model_cfg["context_length"]

                    images = [reader.read_rgb(r["image_path"]) for r in batch]
                    texts = [r["caption"] for r in batch]
                    inputs = processor(
                        text=texts, images=images, return_tensors="pt", padding=True, truncation=False
                    ).to(device)

                    model.train()
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        outputs = model(**inputs, return_loss=True)
                        loss = outputs.loss / accum

                    assert torch.isfinite(loss), "Non-finite loss encountered"
                    scaler.scale(loss).backward()
                    running_loss += float(outputs.loss.item())
                    micro_in_step += 1
                    pairs_exposed += len(batch)
                    unique_groups_seen.update(r["split_group_id"] for r in batch)
                    unique_captions_seen.update(r["caption_id"] for r in batch)

                    if micro_in_step == accum:
                        step_idx = optimizer_steps_done + 1
                        lr_scale = min(1.0, step_idx / warmup_steps)
                        for pg in optimizer.param_groups:
                            pg["lr"] = exp_cfg["learning_rate"] * lr_scale

                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, exp_cfg["max_grad_norm"])
                        optimizer_step_attempts += 1
                        step_applied = scaled_optimizer_step_applied(scaler, optimizer, use_amp)
                        optimizer.zero_grad(set_to_none=True)

                        if not step_applied:
                            skipped_optimizer_steps += 1
                            consecutive_skips += 1
                            logger.warning(
                                "FP16 GradScaler skipped optimizer attempt %d at effective step %d",
                                optimizer_step_attempts, optimizer_steps_done
                            )
                            running_loss = 0.0
                            micro_in_step = 0
                            if consecutive_skips >= 10:
                                raise RuntimeError("Ten consecutive skipped optimizer steps")
                            continue

                        consecutive_skips = 0
                        optimizer_steps_done += 1
                        avg_loss = running_loss / accum
                        running_loss = 0.0
                        micro_in_step = 0
                        window_loss_sum += avg_loss
                        window_updates += 1

                        if (
                            optimizer_steps_done % exp_cfg["val_every_updates"] == 0
                            or optimizer_steps_done == target_updates
                        ):
                            validation_started = time.perf_counter()
                            val_metrics = evaluate_retrieval(
                                model, processor, reader, val_groups, device
                            )
                            val_metrics.update(
                                evaluate_validation_loss(
                                    model, processor, reader, fixed_val_batches, device
                                )
                            )
                            if device == "cuda":
                                torch.cuda.synchronize()
                            periodic_validation_seconds += time.perf_counter() - validation_started
                            mean_window_loss = window_loss_sum / window_updates
                            logger.info(
                                "Step %d/%d | train_loss_mean_window=%.4f (%d updates) | val_mean_R@5=%.4f | val_mean_R@1=%.4f",
                                optimizer_steps_done,
                                target_updates,
                                mean_window_loss,
                                window_updates,
                                val_metrics["mean_R@5"],
                                val_metrics["mean_R@1"],
                            )
                            curve_rows.append(
                                {
                                    "step": optimizer_steps_done,
                                    "train_loss_mean_window": round(mean_window_loss, 6),
                                    "window_updates": window_updates,
                                    **val_metrics,
                                }
                            )
                            best_checkpoint, saved_seconds = save_best_adapter_if_improved(
                                model, adapter_dir, optimizer_steps_done, val_metrics,
                                selection_metric, best_checkpoint
                            )
                            checkpoint_save_seconds += saved_seconds
                            window_loss_sum = 0.0
                            window_updates = 0

                        if optimizer_steps_done >= target_updates:
                            break

            if device == "cuda":
                torch.cuda.synchronize()
            training_loop_seconds_including_validation = (
                time.perf_counter() - training_loop_started
            )
            if device == "cuda":
                peak_pre_reload_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                peak_pre_reload_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024**2), 2)

            adapter_started = time.perf_counter()
            # The adapter directory holds the best validation checkpoint, not the last step.
            # Single fresh-reload sanity check (avoids double-loading base weights).
            if is_qlora:
                from peft import prepare_model_for_kbit_training

                base_reload = load_quantized_clip_base(
                    model_cfg["model_id"], model_cfg["model_revision"], qlora_cfg
                )
                base_reload = prepare_model_for_kbit_training(
                    base_reload, use_gradient_checkpointing=qlora_cfg["use_gradient_checkpointing"]
                )
                reloaded_adapter = PeftModel.from_pretrained(base_reload, adapter_dir)
            else:
                base_reload = CLIPModel.from_pretrained(
                    model_cfg["model_id"], revision=model_cfg["model_revision"]
                )
                reloaded_adapter = PeftModel.from_pretrained(base_reload, adapter_dir).to(device)
            reloaded_metrics = evaluate_retrieval(
                reloaded_adapter, processor, reader, val_groups, device
            )
            reloaded_metrics.update(
                evaluate_validation_loss(
                    reloaded_adapter, processor, reader, fixed_val_batches, device
                )
            )
            if reloaded_metrics != best_checkpoint["validation_metrics"]:
                raise ValueError(
                    "Reloaded adapter validation metrics differ from selected checkpoint: "
                    f"saved={best_checkpoint['validation_metrics']}, reloaded={reloaded_metrics}"
                )
            checkpoint_reload_validation_match = True
            del reloaded_adapter, base_reload
            if device == "cuda":
                torch.cuda.synchronize()
            checkpoint_reload_verification_seconds = time.perf_counter() - adapter_started
            adapter_save_reload_seconds = (
                checkpoint_save_seconds + checkpoint_reload_verification_seconds
            )
            logger.info(
                "Selected adapter from step %d (%s=%.4f); reload-verified at %s",
                best_checkpoint["step"], selection_metric, best_checkpoint["score"], adapter_dir
            )
    finally:
        reader.close()

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_s = round(time.perf_counter() - start_time, 3)

    peak_alloc_mib = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device == "cuda" else 0.0
    )
    peak_reserved_mib = (
        round(torch.cuda.max_memory_reserved() / (1024**2), 2) if device == "cuda" else 0.0
    )
    if args.experiment == "E0":
        peak_pre_reload_alloc_mib = peak_alloc_mib
        peak_pre_reload_reserved_mib = peak_reserved_mib

    curve_path = run_dir / "learning_curve.csv"
    fieldnames = list(curve_rows[0].keys())
    with curve_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curve_rows)

    (run_dir / "validation_metrics.json").write_text(
        json.dumps(
            best_checkpoint["validation_metrics"] if best_checkpoint is not None else val_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    effective_precision = "fp16" if use_amp and args.experiment != "E0" else "fp32"
    efficiency = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "precision": effective_precision,
        "precision_requested": exp_cfg["precision"],
        "precision_scope": (
            "FP16 autocast applies only to training on CUDA; validation runs without autocast. "
            + ("The frozen linear base weights use NF4; other base tensors retain their loaded "
               "or k-bit-prepared dtype." if is_qlora else "The base weights remain FP32.")
        ),
        "base_weight_precision": "nf4" if is_qlora else "fp32",
        "quantized_compute_dtype": qlora_cfg["compute_dtype"] if is_qlora else None,
        "gradient_checkpointing": qlora_cfg["use_gradient_checkpointing"] if is_qlora else False,
        "optimizer_type": "torch.optim.AdamW",
        "wall_clock_seconds_including_val": elapsed_s,
        "training_seconds_excluding_validation": round(
            training_loop_seconds_including_validation - periodic_validation_seconds
            - checkpoint_save_seconds, 3
        ),
        "validation_seconds_including_step0": round(
            initial_validation_seconds + periodic_validation_seconds, 3
        ),
        "adapter_save_reload_seconds": round(adapter_save_reload_seconds, 3),
        "checkpoint_save_seconds": round(checkpoint_save_seconds, 3),
        "checkpoint_reload_verification_seconds": round(
            checkpoint_reload_verification_seconds, 3
        ),
        "timing_scope": (
            "Timers start after dataset and model loading; training includes batch reading, "
            "preprocessing and optimizer updates, excluding validation and checkpoint saves; "
            "total includes validation, checkpoint saves, and adapter reload."
        ),
        "optimizer_updates": optimizer_steps_done,
        "optimizer_step_attempts": optimizer_step_attempts,
        "skipped_optimizer_steps": skipped_optimizer_steps,
        "pairs_exposed": pairs_exposed,
        "throughput_pairs_per_sec": round(pairs_exposed / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "throughput_pairs_per_sec_scope": "whole timed run, including validation and adapter reload",
        "training_throughput_pairs_per_sec": round(
            pairs_exposed / (training_loop_seconds_including_validation
                             - periodic_validation_seconds - checkpoint_save_seconds),
            3,
        ) if training_loop_seconds_including_validation > periodic_validation_seconds + checkpoint_save_seconds else 0.0,
        "training_throughput_pairs_per_sec_scope": (
            "pairs exposed divided by training loop time excluding periodic validation "
            "and checkpoint saves"
        ),
        "unique_groups_seen": len(unique_groups_seen),
        "unique_captions_seen": len(unique_captions_seen),
        "selected_checkpoint_step": best_checkpoint["step"] if best_checkpoint is not None else 0,
        "peak_gpu_memory_allocated_mib": peak_alloc_mib,
        "peak_gpu_memory_reserved_mib": peak_reserved_mib,
        "peak_gpu_memory_before_reload_allocated_mib": peak_pre_reload_alloc_mib,
        "peak_gpu_memory_before_reload_reserved_mib": peak_pre_reload_reserved_mib,
        "peak_gpu_memory_scope": (
            "CUDA peak counters start before model loading. The before-reload peak includes "
            "loading, step-0 validation, training and checkpoint saves; the overall peak "
            "also includes loading and validating the saved adapter alongside the trained model."
        ),
        **audit,
    }
    (run_dir / "efficiency_metrics.json").write_text(
        json.dumps(efficiency, indent=2), encoding="utf-8"
    )

    archive_sha = (
        hashlib.sha256(archive_path.read_bytes()).hexdigest() if archive_path.exists() else "missing"
    )
    manifest = {
        "experiment": args.experiment,
        "run_id": args.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(repo_root),
        "git_worktree_dirty": get_git_worktree_dirty(repo_root),
        "training_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha,
        "dataset_version": dataset.get("dataset_version"),
        "augmentation_version": dataset.get("augmentation_version"),
        "model_configuration": model_cfg,
        "lora_config": lora_cfg if args.experiment != "E0" else None,
        "quantization_config": qlora_cfg,
        "training_config": exp_cfg,
        "comparison_primary_metric": exp_cfg["primary_validation_metric"],
        "checkpoint_selection": (
            {
                "policy": "highest validation metric at step 0, periodic validation, and final step; ties keep earliest",
                "metric": selection_metric,
                "selected_step": best_checkpoint["step"],
                "selected_value": best_checkpoint["score"],
                "adapter_path": "adapter",
            }
            if best_checkpoint is not None else None
        ),
        "validation_loss_protocol": {
            "caption_selection": "one seeded caption per validation image",
            "batch_sampler": "group-aware, fixed batches, no singleton batches",
            "batch_size": exp_cfg["microbatch_size"],
            "seed": validation_seed,
            "pairs_used": sum(len(batch) for batch in fixed_val_batches),
            "batches": len(fixed_val_batches),
            "caption_batch_ids_sha256": hashlib.sha256(
                json.dumps(val_batch_ids, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
        "env": {
            "python": os.sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "peft": peft.__version__,
            **({
                "bitsandbytes": version("bitsandbytes"),
                "accelerate": version("accelerate"),
            } if is_qlora else {}),
            "cuda_available": torch.cuda.is_available(),
        },
        "efficiency": efficiency,
        "final_validation_metrics": val_metrics,
        "selected_validation_metrics": (
            best_checkpoint["validation_metrics"] if best_checkpoint is not None else val_metrics
        ),
        "checkpoint_reload_validation_match": checkpoint_reload_validation_match,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Run complete. Artifacts saved to %s", run_dir)


if __name__ == "__main__":
    main()
