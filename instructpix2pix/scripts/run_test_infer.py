#!/usr/bin/env python3
"""Run batched test-set inference for InstructPix2Pix LoRA and save metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from diffusers import StableDiffusionInstructPix2PixPipeline
from PIL import Image


DEFAULT_PREPARED_ROOT = Path("/home/intern2/fm2026/dino/.prepared_data/instructpix2pix/synthetic_lesion")
DEFAULT_BASE_MODEL = "runwayml/stable-diffusion-v1-5"
DEFAULT_SPLIT = "test_512"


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
    parser = argparse.ArgumentParser(description="Run test split inference and save predictions + metrics.")
    parser.add_argument("--prepared_root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--split", type=str, default=DEFAULT_SPLIT)
    parser.add_argument("--lora_path", type=Path, required=True, help="LoRA directory or lora weight file path.")
    parser.add_argument("--base_model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=7.0)
    parser.add_argument("--image_guidance_scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=0, help="0 means run all.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--wait_for_lora_sec",
        type=int,
        default=0,
        help="Wait timeout for LoRA weights file. 0 disables waiting.",
    )
    parser.add_argument("--poll_interval_sec", type=int, default=10)
    return parser.parse_args()


def resolve_lora_dir(lora_path: Path) -> Path:
    lora_path = lora_path.resolve()
    if lora_path.is_file():
        return lora_path.parent
    return lora_path


def wait_for_lora_weights(lora_dir: Path, timeout_sec: int, poll_interval_sec: int) -> None:
    weights_file = lora_dir / "pytorch_lora_weights.safetensors"
    if weights_file.exists():
        return

    if timeout_sec <= 0:
        raise FileNotFoundError(f"Missing LoRA weights: {weights_file}")

    start = time.time()
    while (time.time() - start) < timeout_sec:
        if weights_file.exists():
            return
        print(f"[WAIT] LoRA weights not found yet: {weights_file}")
        time.sleep(max(1, poll_interval_sec))

    raise TimeoutError(f"Timed out waiting for LoRA weights: {weights_file}")


def load_metadata(prepared_root: Path, split: str) -> tuple[Path, list[dict]]:
    split_dir = prepared_root / split
    meta_path = split_dir / "metadata.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata: {meta_path}")

    rows: list[dict] = []
    with meta_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"No rows found in: {meta_path}")
    return split_dir, rows


def _as_gray_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def compute_metrics(pred_image: Image.Image, target_path: Path) -> tuple[float, float, float]:
    target_img = Image.open(target_path).convert("L")
    pred_gray = pred_image.convert("L")
    if pred_gray.size != target_img.size:
        pred_gray = pred_gray.resize(target_img.size, Image.Resampling.BICUBIC)

    pred = _as_gray_array(pred_gray)
    target = _as_gray_array(target_img)

    mse = float(np.mean((pred - target) ** 2))
    mae = float(np.mean(np.abs(pred - target)))
    psnr = float("inf") if mse <= 0.0 else float(-10.0 * math.log10(mse))
    return mse, mae, psnr


def maybe_load_prediction(path: Path) -> Image.Image | None:
    if not path.exists():
        return None
    return Image.open(path).convert("RGB")


def main() -> None:
    args = parse_args()
    lora_dir = resolve_lora_dir(args.lora_path)
    wait_for_lora_weights(lora_dir, args.wait_for_lora_sec, args.poll_interval_sec)

    split_dir, rows = load_metadata(args.prepared_root.resolve(), args.split)
    start_index = max(0, args.start_index)
    end_index = len(rows)
    if args.max_samples > 0:
        end_index = min(end_index, start_index + args.max_samples)
    if start_index >= end_index:
        raise ValueError(f"Invalid index range: start={start_index}, end={end_index}, total={len(rows)}")

    output_dir = (args.output_dir or (lora_dir / f"test_results_{args.split}")).resolve()
    preds_dir = output_dir / "preds"
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(args.base_model, torch_dtype=dtype)
    adapt_unet_for_instruct_pix2pix(pipe)
    pipe.load_lora_weights(str(lora_dir))
    pipe = pipe.to(device)

    csv_path = output_dir / "metrics.csv"
    fieldnames = [
        "index",
        "input_image",
        "target_image",
        "pred_image",
        "prompt",
        "mse",
        "mae",
        "psnr",
    ]

    per_sample: list[dict] = []
    for idx in range(start_index, end_index):
        row = rows[idx]
        prompt = row["edit_prompt"]
        input_path = split_dir / row["input_image_file_name"]
        target_path = split_dir / row["edited_image_file_name"]
        pred_name = Path(row["edited_image_file_name"]).name
        pred_path = preds_dir / pred_name

        if not input_path.exists():
            raise FileNotFoundError(f"Missing input image: {input_path}")
        if not target_path.exists():
            raise FileNotFoundError(f"Missing target image: {target_path}")

        pred_img = None
        if not args.overwrite:
            pred_img = maybe_load_prediction(pred_path)

        if pred_img is None:
            source_image = Image.open(input_path).convert("RGB")
            generator = torch.Generator(device=device).manual_seed(args.seed + idx)
            pred_img = pipe(
                prompt=prompt,
                image=source_image,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                image_guidance_scale=args.image_guidance_scale,
                generator=generator,
            ).images[0]
            pred_img.save(pred_path)

        mse, mae, psnr = compute_metrics(pred_img, target_path)
        sample_result = {
            "index": idx,
            "input_image": str(input_path),
            "target_image": str(target_path),
            "pred_image": str(pred_path),
            "prompt": prompt,
            "mse": mse,
            "mae": mae,
            "psnr": psnr,
        }
        per_sample.append(sample_result)
        print(
            f"[{idx + 1}/{end_index}] {pred_name} mse={mse:.6f} mae={mae:.6f} "
            f"psnr={'inf' if math.isinf(psnr) else f'{psnr:.3f}'}"
        )

    with csv_path.open("w", encoding="utf-8", newline="") as csv_fp:
        writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
        writer.writeheader()
        for item in per_sample:
            writer.writerow(item)

    mse_vals = [x["mse"] for x in per_sample]
    mae_vals = [x["mae"] for x in per_sample]
    psnr_vals = [x["psnr"] for x in per_sample if not math.isinf(x["psnr"])]
    summary = {
        "num_samples": len(per_sample),
        "start_index": start_index,
        "end_index_exclusive": end_index,
        "mean_mse": float(np.mean(mse_vals)) if mse_vals else None,
        "mean_mae": float(np.mean(mae_vals)) if mae_vals else None,
        "mean_psnr": float(np.mean(psnr_vals)) if psnr_vals else None,
        "lora_dir": str(lora_dir),
        "split": args.split,
        "output_dir": str(output_dir),
        "csv_path": str(csv_path),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[OK] Saved predictions in: {preds_dir}")
    print(f"[OK] Saved per-sample metrics: {csv_path}")
    print(f"[OK] Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
