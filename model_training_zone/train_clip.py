import argparse
import csv
import hashlib
import json
import logging
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import CLIPModel

from model_training_zone.batch_sampler import GroupAwareBatchSampler, normalize_caption
from model_training_zone.build_model import load_clip_and_lora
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


def assert_batch_valid(batch: list[dict], expected_split: str):
    assert len(batch) >= 2, "Batch must not be a singleton"
    gids = [r["split_group_id"] for r in batch]
    assert len(set(gids)) == len(gids), "Duplicate split_group_id in batch"
    caps = [normalize_caption(r["caption"]) for r in batch]
    assert len(set(caps)) == len(caps), "Duplicate normalized caption in batch"
    assert all(r["split"] == expected_split for r in batch), "Split leakage in batch"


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

    named_modules = dict(model.named_modules())
    base = (
        model.get_submodule("base_model.model")
        if hasattr(model, "get_submodule") and "base_model.model" in named_modules
        else model
    )
    proj_name = "visual_projection" if modality == "image" else "text_projection"
    proj = getattr(base, proj_name, None)

    # In transformers 5.27.1, pooler_output can already be projected (e.g. 512-d).
    if proj is not None and pooled.shape[-1] == proj.in_features:
        return proj(pooled)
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

    return {
        "num_images": len(groups),
        "num_captions": len(cap_records),
        "t2i_R@1": round(t2i_r1, 4),
        "t2i_R@5": round(t2i_r5, 4),
        "t2i_R@10": round(t2i_r10, 4),
        "i2t_R@1": round(img_recall(1), 4),
        "i2t_R@5": round(img_recall(5), 4),
        "i2t_R@10": round(img_recall(10), 4),
        "mean_R@1": round(0.5 * (t2i_r1 + img_recall(1)), 4),
        "image_ids_count": len(img_ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["E0", "E1", "E2", "pilot"], required=True)
    parser.add_argument("--config", type=Path, default=Path("model_training_zone/training_config.json"))
    parser.add_argument("--archive", type=Path, help="Override local archive path")
    parser.add_argument("--output-root", type=Path, help="Override artifact runs root")
    parser.add_argument("--expected-sha256", type=str, default="")
    parser.add_argument("--updates", type=int, help="Override optimizer updates (e.g. 15 for pilot)")
    parser.add_argument("--run-id", type=str, default="run001")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    exp_cfg = dict(cfg["experiment_defaults"])
    if args.updates is not None:
        exp_cfg["optimizer_updates"] = args.updates

    seed = exp_cfg["seed"]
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
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    model, processor, audit = load_clip_and_lora(
        model_cfg["model_id"], model_cfg["model_revision"], cfg["lora"]
    )
    model.to(device)

    reader = ZipImageReader(archive_path)
    val_groups = dataset["splits"]["validation"]
    curve_rows = []
    start_time = time.perf_counter()
    pairs_exposed = 0
    unique_groups_seen = set()
    unique_captions_seen = set()
    optimizer_steps_done = 0

    try:
        val_metrics = evaluate_retrieval(model, processor, reader, val_groups, device)
        logger.info("Step 0 validation metrics: %s", val_metrics)
        curve_rows.append({"step": 0, "loss": "", **val_metrics})

        if args.experiment != "E0":
            subsets = (
                ["train_original"]
                if args.experiment in ("E1", "pilot")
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
            use_amp = device == "cuda" and exp_cfg["precision"] == "fp16"
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            target_updates = exp_cfg["optimizer_updates"]
            accum = exp_cfg["grad_accum_steps"]
            warmup_steps = max(1, int(exp_cfg["warmup_fraction"] * target_updates))

            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            micro_in_step = 0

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
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                        optimizer_steps_done += 1
                        avg_loss = running_loss / accum
                        running_loss = 0.0
                        micro_in_step = 0

                        if (
                            optimizer_steps_done % exp_cfg["val_every_updates"] == 0
                            or optimizer_steps_done == target_updates
                        ):
                            val_metrics = evaluate_retrieval(
                                model, processor, reader, val_groups, device
                            )
                            logger.info(
                                "Step %d/%d | loss=%.4f | val_mean_R@1=%.4f",
                                optimizer_steps_done,
                                target_updates,
                                avg_loss,
                                val_metrics["mean_R@1"],
                            )
                            curve_rows.append(
                                {
                                    "step": optimizer_steps_done,
                                    "loss": round(avg_loss, 6),
                                    **val_metrics,
                                }
                            )

                        if optimizer_steps_done >= target_updates:
                            break

            adapter_dir = run_dir / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_dir)

            # Single fresh-reload sanity check (avoids double-loading base weights)
            base_reload = CLIPModel.from_pretrained(
                model_cfg["model_id"], revision=model_cfg["model_revision"]
            )
            reloaded_adapter = PeftModel.from_pretrained(base_reload, adapter_dir)
            del reloaded_adapter, base_reload
            logger.info("Adapter saved and reload-verified at %s", adapter_dir)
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

    curve_path = run_dir / "learning_curve.csv"
    fieldnames = list(curve_rows[0].keys())
    with curve_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curve_rows)

    (run_dir / "validation_metrics.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )

    efficiency = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "precision": exp_cfg["precision"],
        "wall_clock_seconds_including_val": elapsed_s,
        "optimizer_updates": optimizer_steps_done,
        "pairs_exposed": pairs_exposed,
        "throughput_pairs_per_sec": round(pairs_exposed / elapsed_s, 3) if elapsed_s > 0 else 0.0,
        "unique_groups_seen": len(unique_groups_seen),
        "unique_captions_seen": len(unique_captions_seen),
        "peak_gpu_memory_allocated_mib": peak_alloc_mib,
        "peak_gpu_memory_reserved_mib": peak_reserved_mib,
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
        "archive_path": str(archive_path),
        "archive_sha256": archive_sha,
        "dataset_version": dataset.get("dataset_version"),
        "augmentation_version": dataset.get("augmentation_version"),
        "model_configuration": model_cfg,
        "lora_config": cfg["lora"],
        "training_config": exp_cfg,
        "env": {
            "python": os.sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "efficiency": efficiency,
        "final_validation_metrics": val_metrics,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Run complete. Artifacts saved to %s", run_dir)


if __name__ == "__main__":
    main()