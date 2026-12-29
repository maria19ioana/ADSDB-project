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

# Load the pinned CLIP base with frozen NF4 linear layers on CUDA.
def load_quantized_clip_base(model_id: str, revision: str, qlora_cfg: dict):
    import torch
    from transformers import BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA")
    if qlora_cfg != {
        "load_in_4bit": True,
        "quant_type": "nf4",
        "use_double_quant": True,
        "compute_dtype": "float16",
        "use_gradient_checkpointing": False,
    }:
        raise ValueError("Unsupported QLoRA configuration")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=qlora_cfg["quant_type"],
        bnb_4bit_use_double_quant=qlora_cfg["use_double_quant"],
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = CLIPModel.from_pretrained(
        model_id, revision=revision, quantization_config=quantization, device_map="auto"
    )
    if not getattr(base, "is_loaded_in_4bit", False):
        raise RuntimeError("CLIP was not loaded in 4-bit")
    return base

# Attach the same q/v LoRA adapters to the frozen, 4-bit CLIP base.
def load_clip_and_qlora(model_id: str, revision: str, lora_cfg: dict, qlora_cfg: dict):
    import bitsandbytes as bnb
    from peft import prepare_model_for_kbit_training

    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    base = load_quantized_clip_base(model_id, revision, qlora_cfg)
    quantized = [
        (name, module) for name, module in base.named_modules()
        if isinstance(module, bnb.nn.Linear4bit)
    ]
    suffixes = set(lora_cfg.get("target_suffixes", ["q_proj", "v_proj"]))
    targets = [name for name, _ in quantized if name.split(".")[-1] in suffixes]
    if len(targets) != 48 or not any("vision_model" in name for name in targets) or not any(
        "text_model" in name for name in targets
    ):
        raise RuntimeError("Expected 48 quantized q/v targets across both CLIP encoders")
    if not all(str(module.weight.device).startswith("cuda") for name, module in quantized if name in targets):
        raise RuntimeError("Some quantized q/v targets are not on CUDA")

    quantized_weight_ids = {id(module.weight) for _, module in quantized}
    logical_base_params = sum(
        parameter.numel() for parameter in base.parameters()
        if id(parameter) not in quantized_weight_ids
    ) + sum(module.in_features * module.out_features for _, module in quantized)

    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=qlora_cfg["use_gradient_checkpointing"]
    )
    config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=targets,
        bias=lora_cfg.get("bias", "none"),
    )
    model = get_peft_model(base, config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or not all("lora_" in name for name, _ in trainable):
        raise RuntimeError("Unexpected trainable parameters after applying QLoRA")
    trainable_params = sum(parameter.numel() for _, parameter in trainable)
    total_params = logical_base_params + trainable_params
    audit = {
        "total_params": total_params,
        "total_params_scope": "logical CLIP base parameters plus LoRA; 4-bit weights counted unpacked",
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "target_module_count": len(targets),
        "quantized_linear_module_count": len(quantized),
    }
    return model, processor, audit
