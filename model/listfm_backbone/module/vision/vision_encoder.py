import math

import torch
from peft import TaskType
from torch import nn
from transformers import AutoImageProcessor, AutoModel

from ..peft_utils import build_or_load_lora_model, freeze_all_params, freeze_non_lora_params, parse_target_modules


def get_patch_tokens(
    last_hidden_state: torch.Tensor,
    num_register_tokens: int = 0,
) -> torch.Tensor:
    _, tokens, _ = last_hidden_state.shape
    tokens_minus_special = tokens - (1 + num_register_tokens)
    grid_minus = int(math.sqrt(tokens_minus_special))
    if grid_minus * grid_minus == tokens_minus_special:
        start = 1 + num_register_tokens
        return last_hidden_state[:, start:, :]

    tokens_minus_cls = tokens - 1
    grid_minus_cls = int(math.sqrt(tokens_minus_cls))
    if grid_minus_cls * grid_minus_cls == tokens_minus_cls:
        return last_hidden_state[:, 1:, :]

    grid_full = int(math.sqrt(tokens))
    if grid_full * grid_full == tokens:
        return last_hidden_state

    raise ValueError(f"Unexpected token count: {tokens}")


def patch_tokens_to_map(
    patch_tokens: torch.Tensor,
) -> torch.Tensor:
    batch, tokens, dim = patch_tokens.shape
    grid = int(math.sqrt(tokens))
    if grid * grid != tokens:
        raise ValueError(f"Patch tokens do not form a square grid: {tokens}")
    return patch_tokens.reshape(batch, grid, grid, dim)


class VisionEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        adapter_path: str | None = None,
        lora_r: int = 4,
        lora_alpha: int = 8,
        lora_dropout: float = 0.05,
        lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj",
        enabled: bool = True,
        input_size: int | None = None,
        input_is_normalized: bool = True,
    ) -> None:
        super().__init__()

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        base_model = AutoModel.from_pretrained(model_name)
        if enabled:
            self.encoder = build_or_load_lora_model(
                model=base_model,
                task_type=TaskType.FEATURE_EXTRACTION,
                target_modules=parse_target_modules(lora_target_modules),
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                adapter_path=adapter_path,
            )
            freeze_non_lora_params(self.encoder)
        else:
            self.encoder = base_model
            freeze_all_params(self.encoder)
            self.encoder.eval()

        self.input_size = input_size
        self.input_is_normalized = input_is_normalized

    def _prepare_inputs(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        if x.dim() != 4:
            raise NotImplementedError("x dim should be 4")

        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        elif x.shape[1] == 2:
            x = torch.cat([x, x[:, :1]], dim=1)
        elif x.shape[1] != 3:
            raise ValueError(f"Expected 1, 2, or 3 channels, got {x.shape[1]}")

        kwargs = {}
        kwargs["do_resize"] = False
        if self.input_is_normalized:
            kwargs["do_rescale"] = False
            kwargs["do_normalize"] = False
        inputs = self.processor(
            images=x,
            return_tensors="pt",
            input_data_format="channels_first",
            **kwargs,
        )
        pixel_values = inputs["pixel_values"].to(device=x.device, dtype=x.dtype)
        return pixel_values

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = True,
    ) -> tuple[torch.Tensor, list[torch.Tensor]] | torch.Tensor:
        pixel_values = self._prepare_inputs(x)
        outputs = self.encoder(
            pixel_values=pixel_values,
            output_hidden_states=return_intermediates,
            return_dict=True,
        )
        num_register_tokens = getattr(self.encoder.config, "num_register_tokens", 0)
        if not return_intermediates:
            patch_tokens = get_patch_tokens(outputs.last_hidden_state, num_register_tokens)
            return patch_tokens_to_map(patch_tokens)

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None:
            raise RuntimeError("Vision encoder did not return hidden states.")

        intermediate_maps = [
            patch_tokens_to_map(get_patch_tokens(hidden_state, num_register_tokens))
            for hidden_state in hidden_states
        ]
        if len(intermediate_maps) < 13:
            raise RuntimeError(f"Expected at least 13 hidden states, got {len(intermediate_maps)}.")
        if len(intermediate_maps) > 13:
            intermediate_maps = intermediate_maps[:13]

        final_map = patch_tokens_to_map(get_patch_tokens(outputs.last_hidden_state, num_register_tokens))
        return final_map, intermediate_maps


if __name__ == "__main__":
    model = VisionEncoder()
    x = torch.randn(2, 2, 512, 512)
    out, intermediates = model(x, return_intermediates=True)
    print(f"out shape: {out.shape}")
    print(f"intermediate layers: {len(intermediates)}")
