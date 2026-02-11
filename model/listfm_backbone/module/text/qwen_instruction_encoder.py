from __future__ import annotations

import torch
from peft import TaskType
from torch import Tensor, nn
from transformers import AutoModelForCausalLM

from ..peft_utils import build_or_load_lora_model, freeze_all_params, freeze_non_lora_params, parse_target_modules


class QwenInstructionEncoder(nn.Module):
    def __init__(
        self,
        model_path: str,
        adapter_path: str | None,
        embed_dim: int,
        lora_r: int = 4,
        lora_alpha: int = 8,
        lora_dropout: float = 0.05,
        lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj",
        enabled: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.enabled = enabled
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=True,
        )

        if enabled:
            self.model = build_or_load_lora_model(
                model=base_model,
                task_type=TaskType.CAUSAL_LM,
                target_modules=parse_target_modules(lora_target_modules),
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                adapter_path=adapter_path,
            )
            freeze_non_lora_params(self.model)
        else:
            self.model = base_model
            freeze_all_params(self.model)
            self.model.eval()

        hidden_size = self.model.config.hidden_size
        self.proj = nn.Linear(hidden_size, embed_dim, bias=False)
        if not self.enabled:
            self.proj.weight.requires_grad_(False)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True,
        )
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs.hidden_states[-1]
        if hidden.dtype != self.proj.weight.dtype:
            hidden = hidden.to(self.proj.weight.dtype)
        full_feat = self.proj(hidden)

        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
            pooled = full_feat[torch.arange(full_feat.shape[0], device=full_feat.device), lengths]
        else:
            pooled = full_feat[:, -1]

        return pooled, full_feat
