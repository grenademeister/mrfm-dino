from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

prob_half: float = 0.5
METADATA_RESOLUTION = 512
TRANSFORM_RESIZE = 256
DATA_ROOT = Path(
    os.environ.get(
        "INSTRUCT_PIX2PIX_ROOT",
        "/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop",
    )
)


def make_transform(resize_size: int = TRANSFORM_RESIZE) -> v2.Compose:
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.5,),
        std=(0.5,),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])


def _split_to_name(split: str) -> str:
    split_map = {
        "train": "train",
        "valid": "val",
        "val": "val",
        "test": "test",
    }
    if split not in split_map:
        raise ValueError(f"Unknown split: {split}")
    return split_map[split]


def _extract_task_name(image_path: Path) -> str:
    try:
        rel = image_path.relative_to(DATA_ROOT)
    except ValueError:
        return "unknown"

    if len(rel.parts) == 0:
        return "unknown"

    task_name = rel.parts[0]
    if task_name == "metadata":
        return "unknown"
    return task_name


def _get_available_tasks(split_name: str) -> set[str]:
    split_dir = f"{split_name}_{METADATA_RESOLUTION}"
    tasks: set[str] = set()

    for task_dir in DATA_ROOT.iterdir():
        if not task_dir.is_dir() or task_dir.name == "metadata":
            continue
        if (task_dir / split_dir).is_dir():
            tasks.add(task_dir.name)

    return tasks


def _requested_tasks(file_path: list[str], split_name: str) -> set[str]:
    available = _get_available_tasks(split_name)
    requested: set[str] = set()

    for raw_path in file_path:
        p = Path(raw_path)
        for token in p.parts:
            if token in available:
                requested.add(token)

        if p.name in {"train", "val", "valid", "test"} and p.parent.name in available:
            requested.add(p.parent.name)

    return requested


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
    file_list: list[dict[str, str]]
    training_mode: bool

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

        del acs_num, parallel_factor, data_type, subject_num, train_percent, slice_per_subject

        self.training_mode = training_mode

        split_name = _split_to_name(split)
        split_dir = f"{split_name}_{METADATA_RESOLUTION}"
        metadata_paths = sorted(
            {
                *DATA_ROOT.glob(f"metadata/{split_dir}/*.jsonl"),
                *DATA_ROOT.glob(f"*/metadata/{split_dir}/*.jsonl"),
            }
        )
        if not metadata_paths:
            raise FileNotFoundError(
                f"No metadata jsonl found at {DATA_ROOT} for split '{split_name}'"
            )

        task_filter = _requested_tasks(file_path=file_path, split_name=split_name)
        total_list: list[dict[str, str]] = []

        for meta_path in metadata_paths:
            with meta_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    record = json.loads(line)
                    image_path = Path(record["image"])
                    label_path = Path(record["label"])

                    if not image_path.is_absolute():
                        image_path = DATA_ROOT / image_path
                    if not label_path.is_absolute():
                        label_path = DATA_ROOT / label_path

                    task_name = _extract_task_name(image_path)
                    if task_filter and task_name not in task_filter:
                        continue

                    total_list.append(
                        {
                            "image": str(image_path),
                            "label": str(label_path),
                            "task_name": task_name,
                        }
                    )

        if debug_mode:
            total_list = total_list[:100] if split == "train" else total_list[:10]
        else:
            total_list = total_list if split == "train" else total_list[:200]

        self.file_list = total_list
        self.transform = make_transform(TRANSFORM_RESIZE)

        print(f"Baseline DataWrapper initialized with {len(self.file_list)} samples.")
        print(f"Requested roots: {file_path}")

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.file_list[idx]

        img = self.transform(Image.open(sample["image"]).convert("L"))
        tgt = self.transform(Image.open(sample["label"]).convert("L"))

        if self.training_mode:
            if random.random() < prob_half:
                img = torch.flip(img, dims=[2])
                tgt = torch.flip(tgt, dims=[2])
            if random.random() < prob_half:
                img = torch.flip(img, dims=[1])
                tgt = torch.flip(tgt, dims=[1])

        task_name = sample["task_name"]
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
