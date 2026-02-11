import argparse
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from params_data import TEST_DATASET, TRAIN_DATASET, VALID_DATASET

DEFAULT_RUN_DIR = "/home/intern2/fm2026/mrfm-intern/code_it_dino_llm"
RUN_DIR = os.environ.get("RUN_DIR", f"{DEFAULT_RUN_DIR}/logs")


@dataclass
class GeneralConfig:
    # Dataset
    train_dataset: list[str] = field(default_factory=lambda: TRAIN_DATASET)
    valid_dataset: list[str] = field(default_factory=lambda: VALID_DATASET)
    test_dataset: list[str] = field(default_factory=lambda: TEST_DATASET)
    debugmode: bool = False
    data_type: str = "*.mat"

    # Logging
    log_lv: str = "INFO"
    run_dir: Path = Path(RUN_DIR)
    init_time: float = 0.0
    project_name: str = "code_it_dino_llm"
    log_with: Literal["tensorboard"] = "tensorboard"
    tb_log_dir: str = "tb"
    tb_log_batch: bool = True
    tb_test_image_count: int = 10
    tb_log_tail_lines: int = 80
    model_variant: Literal["it", "decoder_pretrain"] = "it"

    # Runtime QoL
    test_run_steps: int = 0
    mixed_precision: Literal["fp16", "no"] = "fp16"
    gradient_accumulation_steps: int = 1

    # Optimizer
    optimizer: Literal["adam", "adamw"] = "adamw"
    loss_model: Literal["l1", "l2"] = "l2"
    lr: float = 5e-4
    lr_decay: float = 0.95
    lr_tol: int = 1
    lr_schedule: Literal["exp", "cosine_warmup"] = "exp"
    lr_min: float = 1e-5
    lr_max_final: float = 1e-4
    lr_warmup_epochs: int = 2

    # Train params
    train_batch: int = 16
    train_shuffle: bool = True
    valid_batch: int = 128
    train_epoch: int = 80
    logging_density: int = 4
    valid_interval: int = 1
    valid_tol: int = 0
    num_workers: int = 4
    save_val: bool = True
    save_max_idx: int = 100

    # Pretrained
    pretrained: str = "/fast_storage/intern/code/share/checkpoint_3m.ckpt"
    use_bottleneck: bool = True
    grad_encoder: bool = True
    from_scratch: bool = False

    # DINO vision encoder
    dino_model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dino_adapter_path: str = ""
    dino_lora_r: int = 1
    dino_lora_alpha: int = 8
    dino_lora_dropout: float = 0.2
    dino_lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj"
    dino_input_is_normalized: bool = True

    # Qwen instruction encoder
    qwen_model_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_adapter_path: str = ""
    qwen_lora_r: int = 1
    qwen_lora_alpha: int = 8
    qwen_lora_dropout: float = 0.2
    qwen_lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj"
    qwen_max_length: int = 128
    qwen_use_fast: bool = True
    qwen_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    freeze_backbone_encoders: bool = True

    # Decoder v2
    decoder_version: int = 2
    decoder_latent_channels: int = 256
    decoder_conditioned_blocks: int = 4
    decoder_checkpoint_blocks: bool = True

    # Rectified flow
    flow_t_min: float = 0.0
    flow_t_max: float = 1.0
    flow_eval_t: float = 0.9
    flow_noise_std: float = 1.0
    flow_eval_steps: int = 20
    flow_eval_eps: float = 1e-4

    # Data params
    acs_num: int = 24
    parallel_factor: int = 4
    subject_num: int = 3
    train_percent: float = 1.0
    slice_per_subject: int = 100

    tag: str = ""

    # Resume
    resume: bool = False
    resume_path: str = (
        "/home/intern2/fm2026/mrfm-intern/code_it_dino_llm/logs/00006_train/checkpoints/checkpoint_latest.ckpt"
    )


parser = argparse.ArgumentParser(description="Training Configuration")
config_defaults = asdict(GeneralConfig())

for key, default_value in config_defaults.items():
    if isinstance(default_value, bool):
        parser.add_argument(
            f"--{key}",
            type=lambda x: x.lower() in ("true", "t", "yes", "y", "1"),
            default=None,
            help=f"Set {key} (true/false, default: {default_value})",
        )
    else:
        parser.add_argument(
            f"--{key}",
            type=type(default_value),
            default=None,
            help=f"Override for {key}",
        )


config = GeneralConfig()
args = parser.parse_args()

for key, value in vars(args).items():
    if value is not None and hasattr(config, key):
        setattr(config, key, value)

if config.resume and args.pretrained is not None and args.resume_path is None:
    config.resume_path = config.pretrained
