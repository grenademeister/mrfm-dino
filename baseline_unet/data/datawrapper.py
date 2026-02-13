from __future__ import annotations

import glob
import random
from dataclasses import dataclass
from enum import IntEnum

import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset

from datawrapper.warpper_utils import interpolate_to_target_width, resize_512

prob_half: float = 0.5
norm_eps: float = 1e-6
MAX_BASELINE_SAMPLES = 9000


def _normalize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    mean = tensor.mean()
    std = tensor.std(unbiased=False).clamp_min(norm_eps)
    return (tensor - mean) / std


class DataKey(IntEnum):
    Input = 0
    Label = 1
    TaskName = 2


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


class DataWrapper(Dataset):
    file_list: list[str]
    training_mode: bool
    file_path_list: list[str]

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
    ) -> None:
        super().__init__()

        del acs_num, parallel_factor, subject_num, train_percent, slice_per_subject

        total_list: list[str] = []
        self.file_path_list = file_path

        for root in file_path:
            files = glob.glob(f"{root}/{data_type}")
            if debug_mode:
                files = files[:100] if split == "train" else files[:10]
            else:
                files = files[:10000] if split == "train" else files[:200]
            total_list += files

        if len(total_list) > MAX_BASELINE_SAMPLES:
            total_list = random.sample(total_list, MAX_BASELINE_SAMPLES)

        self.file_list = sorted(total_list)
        self.training_mode = training_mode
        print(f"Baseline DataWrapper initialized with {len(self.file_list)} samples.")
        print(f"Requested roots: {file_path}")

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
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

        img = resize_512(interpolate_to_target_width(img, target_size=512))
        tgt = resize_512(interpolate_to_target_width(tgt, target_size=512))
        img = _normalize_tensor(img)
        tgt = _normalize_tensor(tgt)

        current_file = self.file_list[idx]
        task_name = "unknown"
        for base_path in self.file_path_list:
            if current_file.startswith(base_path):
                task_name = base_path.rstrip("/").split("/")[-2]
                break

        return img, tgt, task_name

    def __len__(
        self,
    ) -> int:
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
