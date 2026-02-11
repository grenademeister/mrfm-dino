from __future__ import annotations

from pathlib import Path
from typing import Any

from peft import LoraConfig, PeftModel, get_peft_model


def parse_target_modules(target_modules: str) -> list[str]:
    modules = [module.strip() for module in target_modules.split(",") if module.strip()]
    if not modules:
        raise ValueError("LoRA target_modules cannot be empty.")
    return modules


def build_or_load_lora_model(
    model: Any,
    task_type: Any,
    target_modules: list[str],
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    adapter_path: str | None,
) -> Any:
    if adapter_path:
        adapter_dir = Path(adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter path does not exist: {adapter_path}")
        return PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=task_type,
        target_modules=target_modules,
    )
    return get_peft_model(model, lora_cfg)


def freeze_non_lora_params(model: Any) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name.lower())


def freeze_all_params(model: Any) -> None:
    for param in model.parameters():
        param.requires_grad_(False)
