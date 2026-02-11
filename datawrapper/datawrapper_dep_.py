import glob
import random
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset

from datawrapper.warpper_utils import interpolate_to_target_width, resize_512

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

prob_half: float = 0.5
norm_eps: float = 1e-6


def _coerce_matlab_text(value: object) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 1:
            value = value.item()
        else:
            value = value.flatten()
            if value.dtype.kind in {"U", "S"}:
                value = "".join(str(v) for v in value)
            else:
                value = str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _normalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    mean = tensor.mean()
    std = tensor.std(unbiased=False).clamp_min(norm_eps)
    return (tensor - mean) / std


class DataKey(IntEnum):
    Input = 0
    Label = 1
    InstructionLLMIds = 2
    InstructionLLMAttention = 3
    TaskName = 4


@dataclass
class LoaderConfig:
    batch: int
    num_workers: int
    shuffle: bool
    debug_mode: bool
    acs_num: int
    parallel_factor: int
    data_type: str
    subject_num: int
    train_percent: float
    slice_per_subject: int
    qwen_model_path: str
    qwen_max_length: int
    qwen_use_fast: bool


class DataWrapper(Dataset):
    file_list: list[str]
    training_mode: bool
    acs_num: int
    parallel_factor: int
    file_path_list: list[str]
    qwen_model_path: str
    qwen_max_length: int
    qwen_use_fast: bool
    qwen_tokenizer: "AutoTokenizer | None"

    def __init__(
        self,
        file_path: list[str],
        training_mode: bool,
        debug_mode: bool,
        acs_num: int,
        parallel_factor: int,
        data_type: str,
        subject_num: int,
        train_percent: float,
        slice_per_subject: int,
        split: str,
        qwen_model_path: str,
        qwen_max_length: int,
        qwen_use_fast: bool,
    ):
        super().__init__()

        total_list: list[str] = []
        self.file_path_list = file_path

        for _file_path in file_path:
            files = glob.glob(f"{_file_path}/{data_type}")
            if debug_mode:
                files = files[:100] if split == "train" else files[:10]
            else:
                files = files[:10000] if split == "train" else files[:200]
            total_list += files

        self.file_list = sorted(total_list)
        self.training_mode = training_mode

        self.acs_num = acs_num
        self.parallel_factor = parallel_factor

        self.qwen_model_path = qwen_model_path
        self.qwen_max_length = qwen_max_length
        self.qwen_use_fast = qwen_use_fast
        self.qwen_tokenizer = None
        if self.qwen_model_path:
            if AutoTokenizer is None:
                raise ImportError(
                    "transformers is required for Qwen tokenizer in DataWrapper"
                )
            self.qwen_tokenizer = AutoTokenizer.from_pretrained(
                self.qwen_model_path,
                use_fast=self.qwen_use_fast,
                trust_remote_code=True,
            )
            if self.qwen_tokenizer.pad_token_id is None:
                self.qwen_tokenizer.pad_token = self.qwen_tokenizer.eos_token

        print(f"DataWrapper initialized with {len(self.file_list)} samples.")
        print(f"Working directory: {file_path}")

    def __getitem__(
        self,
        idx: int,
    ):
        sample = loadmat(self.file_list[idx])

        img = torch.from_numpy(sample["image"]).unsqueeze(0).to(torch.float32)
        tgt = torch.from_numpy(sample["label"]).unsqueeze(0).to(torch.float32)

        if self.training_mode:
            if random.random() < prob_half:
                img = torch.flip(img, dims=[2])
                tgt = torch.flip(tgt, dims=[2])
            if random.random() < prob_half:
                img = torch.flip(img, dims=[1])
                tgt = torch.flip(tgt, dims=[1])

        img = interpolate_to_target_width(img, target_size=512)
        img = resize_512(img)
        tgt = resize_512(interpolate_to_target_width(tgt, target_size=512))

        img = _normalize_tensor(img)
        tgt = _normalize_tensor(tgt)

        if self.qwen_tokenizer is None:
            raise ValueError(
                "qwen_model_path must be set for LLM instruction conditioning."
            )

        instruction = _coerce_matlab_text(sample["instruction"][0][0])
        llm_inputs = self.qwen_tokenizer(
            instruction,
            padding="max_length",
            truncation=True,
            max_length=self.qwen_max_length,
            return_tensors="pt",
        )
        instruction_llm_ids = llm_inputs["input_ids"].squeeze(0).to(torch.long)
        instruction_llm_mask = llm_inputs["attention_mask"].squeeze(0).to(torch.long)

        current_file = self.file_list[idx]
        task_name = "unknown"
        for base_path in self.file_path_list:
            if current_file.startswith(base_path):
                task_name = base_path.rstrip("/").split("/")[-2]
                break

        return (
            img,
            tgt,
            instruction_llm_ids,
            instruction_llm_mask,
            task_name,
        )

    def __len__(self) -> int:
        return len(self.file_list)


def get_data_wrapper_loader(
    file_path: list[str],
    training_mode: bool,
    loader_cfg: LoaderConfig,
    split: str,
) -> tuple[DataLoader, DataWrapper, int]:
    dataset = DataWrapper(
        file_path=file_path,
        training_mode=training_mode,
        debug_mode=loader_cfg.debug_mode,
        acs_num=loader_cfg.acs_num,
        parallel_factor=loader_cfg.parallel_factor,
        data_type=loader_cfg.data_type,
        subject_num=loader_cfg.subject_num,
        train_percent=loader_cfg.train_percent,
        slice_per_subject=loader_cfg.slice_per_subject,
        split=split,
        qwen_model_path=loader_cfg.qwen_model_path,
        qwen_max_length=loader_cfg.qwen_max_length,
        qwen_use_fast=loader_cfg.qwen_use_fast,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=loader_cfg.batch,
        num_workers=loader_cfg.num_workers,
        pin_memory=True,
        persistent_workers=loader_cfg.num_workers > 0,
        shuffle=loader_cfg.shuffle,
        drop_last=training_mode,
    )

    return dataloader, dataset, len(dataset)
