#!/usr/bin/env python3
"""Run one InstructPix2Pix inference sample with trained LoRA weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from diffusers import StableDiffusionInstructPix2PixPipeline
from PIL import Image


DEFAULT_PREPARED_ROOT = Path("/home/intern2/fm2026/dino/.prepared_data/instructpix2pix/synthetic_lesion")
DEFAULT_BASE_MODEL = "runwayml/stable-diffusion-v1-5"


def adapt_unet_for_instruct_pix2pix(pipe: StableDiffusionInstructPix2PixPipeline) -> None:
    """Expand UNet conv_in from 4->8 channels for InstructPix2Pix conditioning."""
    if pipe.unet.config.in_channels == 8:
        return

    old_conv = pipe.unet.conv_in
    new_conv = nn.Conv2d(
        8,
        old_conv.out_channels,
        old_conv.kernel_size,
        old_conv.stride,
        old_conv.padding,
        bias=old_conv.bias is not None,
    ).to(device=old_conv.weight.device, dtype=old_conv.weight.dtype)

    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, : old_conv.in_channels, :, :].copy_(old_conv.weight)
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)

    pipe.unet.conv_in = new_conv
    pipe.unet.register_to_config(in_channels=8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke inference for synthetic_lesion InstructPix2Pix LoRA.")
    parser.add_argument("--prepared_root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--split", type=str, default="val_512")
    parser.add_argument("--index", type=int, default=0, help="Sample index within metadata.jsonl.")
    parser.add_argument("--lora_path", type=Path, required=True, help="Path to LoRA output directory.")
    parser.add_argument("--base_model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--image_guidance_scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_sample(prepared_root: Path, split: str, index: int) -> tuple[str, Path]:
    split_dir = prepared_root / split
    meta_path = split_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as fp:
        rows = [json.loads(line) for line in fp]
    if not rows:
        raise RuntimeError(f"No rows found in {meta_path}")
    if index < 0 or index >= len(rows):
        raise IndexError(f"Index {index} out of range for {meta_path} ({len(rows)} rows)")

    row = rows[index]
    prompt = row["edit_prompt"]
    image_path = split_dir / row["input_image_file_name"]
    if not image_path.exists():
        raise FileNotFoundError(f"Missing input image: {image_path}")
    return prompt, image_path


def main() -> None:
    args = parse_args()
    prompt, image_path = load_sample(args.prepared_root, args.split, args.index)

    if not args.lora_path.exists():
        raise FileNotFoundError(f"LoRA path does not exist: {args.lora_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    generator = torch.Generator(device=device).manual_seed(args.seed)

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(args.base_model, torch_dtype=dtype)
    adapt_unet_for_instruct_pix2pix(pipe)
    pipe.load_lora_weights(str(args.lora_path))
    pipe = pipe.to(device)

    image = Image.open(image_path).convert("RGB")
    result = pipe(
        prompt=prompt,
        image=image,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        image_guidance_scale=args.image_guidance_scale,
        generator=generator,
    ).images[0]

    output_path = args.output_path or (args.lora_path / "smoke_pred.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)

    print(f"[OK] prompt: {prompt}")
    print(f"[OK] input:  {image_path}")
    print(f"[OK] output: {output_path}")


if __name__ == "__main__":
    main()
