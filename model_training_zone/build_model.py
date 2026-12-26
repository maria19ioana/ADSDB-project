from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import CLIPModel, CLIPProcessor


def load_clip_and_lora(model_id: str, revision: str, lora_cfg: dict):
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    base = CLIPModel.from_pretrained(model_id, revision=revision)

    suffixes = set(lora_cfg.get("target_suffixes", ["q_proj", "v_proj"]))
    targets = [
        name
        for name, module in base.named_modules()
        if isinstance(module, nn.Linear) and name.split(".")[-1] in suffixes
    ]
    if not any("vision_model" in name for name in targets):
        raise ValueError("No vision_model LoRA targets found in CLIPModel")
    if not any("text_model" in name for name in targets):
        raise ValueError("No text_model LoRA targets found in CLIPModel")

    for param in base.parameters():
        param.requires_grad = False

    config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=targets,
        bias=lora_cfg.get("bias", "none"),
    )
    model = get_peft_model(base, config)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or not all("lora_" in n for n, _ in trainable):
        raise ValueError("Unexpected trainable parameters after applying LoRA")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for _, p in trainable)
    audit = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "target_module_count": len(targets),
    }
    return model, processor, audit