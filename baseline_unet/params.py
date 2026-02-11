from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = str(DEFAULT_PROJECT_ROOT / "logs_baseline")
DEFAULT_SINGLE_TASK_ROOT = (
    "/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop/accelerated_reconstruction"
)


def _resolve_single_task_root() -> str:
    data_roots = os.environ.get("DATA_ROOTS", "")
    if data_roots:
        roots = [part.strip() for part in data_roots.split(",") if part.strip()]
        if len(roots) != 1:
            raise ValueError(
                f"DATA_ROOTS must contain exactly one task root for baseline training, got {len(roots)}: {roots}"
            )
        return roots[0]

    data_root = os.environ.get("DATA_ROOT", "").strip()
    if data_root:
        return data_root

    return DEFAULT_SINGLE_TASK_ROOT


def _split_dataset_paths() -> tuple[list[str], list[str], list[str]]:
    task_root = _resolve_single_task_root().rstrip("/")
    train = [f"{task_root}/train"]
    valid = [f"{task_root}/val"]
    test = [f"{task_root}/test"]
    return train, valid, test


TRAIN_DATASET, VALID_DATASET, TEST_DATASET = _split_dataset_paths()
RUN_DIR = os.environ.get("RUN_DIR", DEFAULT_RUN_DIR)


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
    project_name: str = "baseline_unet"
    log_with: Literal["tensorboard"] = "tensorboard"
    tb_log_batch: bool = True

    # Runtime QoL
    test_run_steps: int = 0
    mixed_precision: Literal["fp16", "no"] = "fp16"
    gradient_accumulation_steps: int = 1

    # Optimizer
    optimizer: Literal["adam", "adamw"] = "adamw"
    loss_model: Literal["l1", "l2"] = "l2"
    lr: float = 1e-3
    lr_decay: float = 0.95
    lr_tol: int = 1
    lr_schedule: Literal["exp", "cosine_warmup"] = "exp"
    lr_min: float = 1e-5
    lr_max_final: float = 1e-4
    lr_warmup_epochs: int = 2

    # Train params
    train_batch: int = 16
    valid_batch: int = 64
    train_epoch: int = 80
    valid_interval: int = 1
    valid_tol: int = 0
    num_workers: int = 4
    save_val: bool = True
    save_max_idx: int = 100

    # UNet baseline model
    unet_in_channels: int = 1
    unet_out_channels: int = 1
    unet_base_channels: int = 32
    unet_levels: int = 4

    # Data params (kept for loader interface parity)
    acs_num: int = 24
    parallel_factor: int = 4
    subject_num: int = 3
    train_percent: float = 1.0
    slice_per_subject: int = 100

    tag: str = "baseline_unet"


parser = argparse.ArgumentParser(description="Baseline UNet Training Configuration")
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
