# Minimal InstructPix2Pix LoRA Setup (`synthetic_lesion`)

This folder provides a minimal, self-contained setup to fine-tune InstructPix2Pix with LoRA on:

`/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/synthetic_lesion`

## Files
- `scripts/train_instruct_pix2pix_lora.py`: vendored diffusers training script (with SD-v1.5 conv-in compatibility fix)
- `scripts/prepare_synthetic_lesion_metadata.py`: non-destructive metadata adapter for `datasets` `imagefolder`
- `scripts/smoke_infer.py`: single-sample inference smoke test with trained LoRA weights
- `scripts/run_test_infer.py`: batch inference on prepared test split with per-sample metrics
- `run_smoke.sh`: short sanity run profile
- `run_full.sh`: full training profile
- `run_test_infer.sh`: post-training test inference runner

## Environment
- Python: `/home/intern2/.conda/envs/fm/bin/python`
- Accelerate: `/home/intern2/.conda/envs/fm/bin/accelerate`
- Base model: `runwayml/stable-diffusion-v1-5`

## 1) Prepare metadata only
```bash
/home/intern2/.conda/envs/fm/bin/python instructpix2pix/scripts/prepare_synthetic_lesion_metadata.py
```

Prepared output root:
`/home/intern2/fm2026/dino/.prepared_data/instructpix2pix/synthetic_lesion`

Each split (`train_512`, `val_512`, `test_512`) gets:
- symlink `images -> <original split>/images`
- symlink `labels -> <original split>/labels`
- `metadata.jsonl` with:
  - `input_image_file_name`
  - `edited_image_file_name`
  - `edit_prompt`

The original dataset is not modified.

## 2) Smoke training run
```bash
bash instructpix2pix/run_smoke.sh
```

Default smoke output:
`/home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_smoke`

Common overrides:
```bash
GPU=0,1 OUTPUT_DIR=/path/to/out MAX_TRAIN_STEPS=300 bash instructpix2pix/run_smoke.sh
```

## 3) Full training run
```bash
bash instructpix2pix/run_full.sh
```

Default full output:
`/home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_full`

Common overrides:
```bash
GPU=0,1 MAX_TRAIN_STEPS=12000 OUTPUT_DIR=/path/to/out bash instructpix2pix/run_full.sh
```

## 4) Inference smoke check
After training creates LoRA weights in the output directory:

```bash
/home/intern2/.conda/envs/fm/bin/python instructpix2pix/scripts/smoke_infer.py \
  --lora_path /home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_smoke
```

Default output image:
`<lora_path>/smoke_pred.png`

## 5) Test set inference (after training)
Run on prepared `test_512`, save predicted images + `metrics.csv` + `summary.json`:

```bash
LORA_PATH=/home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_full \
bash instructpix2pix/run_test_infer.sh
```

If `run_full.sh` is still running in background, wait until LoRA appears:

```bash
LORA_PATH=/home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_full \
WAIT_FOR_LORA_SEC=86400 \
bash instructpix2pix/run_test_infer.sh
```

Quick check on 5 samples:

```bash
LORA_PATH=/home/intern2/fm2026/dino/logs_ip2p/synthetic_lesion_lora_full \
MAX_SAMPLES=5 \
bash instructpix2pix/run_test_infer.sh
```
