# Role
Support MRI foundation-model experimentation with emphasis on identifying critical issues and implementing targeted features.

# Warning
- Never stop running training processes without explicit user authorization.
- Never delete or modify `logs/`, checkpoints, or run artifacts without explicit user authorization.
- Prefer read-only verification unless the user explicitly asks for runtime/process actions.
- Keep the code change minimal and concise as possible. Complex code always leads to bad results.

# Codebase Overview
This folder now trains an instruction-tuned MRI model with:
- DINO vision encoder
- image bottleneck fusion block
- instruction-conditioned vision decoder
- Qwen instruction encoder (only text path)
- LoRA adapters on DINO + Qwen via `peft` (base weights frozen)

Legacy CLIP/BPE text-tokenizer pipelines were removed from runtime training.

## Entry Points
- `run.sh`: launches training with `accelerate launch` and starts TensorBoard.
- `train.py`: main training entrypoint (Accelerate-based).

## Configuration
- `params.py`: runtime/train config dataclass + CLI overrides.
- `params_data.py`: dataset root expansion and split paths.

## Data Pipeline
- `datawrapper/datawrapper.py`: loads `.mat`, normalizes image/label, tokenizes instruction with Qwen tokenizer.
- `datawrapper/warpper_utils.py`: resize/shape helpers.

## Training + Evaluation
- `core_funcs.py`: optimizer/lr helpers, train/eval loops, rectified-flow sampling, checkpoint save/load.
- `common/`: logging, metric utilities, wrappers.

## Models
- `model/listfm_it.py`: instruction-tuning model wrapper (Qwen instruction conditioning).
- `model/listfm_backbone/listfm_backbone.py`: DINO encoder + bottleneck backbone config.
- `model/listfm_backbone/module/text/qwen_instruction_encoder.py`: Qwen feature extractor.
- `model/listfm_backbone/module/peft_utils.py`: LoRA helper utilities shared by DINO/Qwen encoders.
- `model/listfm_backbone/module/vision/vision_text_decoder.py`: instruction-conditioned decoder.

## Utilities
- `kill.sh`, `tail.sh`, `dellog.sh`: run management helpers.
- `dapt/`: optional LoRA DAPT tooling for Qwen, decoupled from main training runtime.
