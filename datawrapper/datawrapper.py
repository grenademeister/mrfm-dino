import json
import random
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from transformers import AutoTokenizer

prob_half: float = 0.5

DATA_ROOT = Path("/fast_storage/intern/data/instruction_tuning/instruct_pix2pix_crop")
METADATA_RESOLUTION = 512
TRANSFORM_RESIZE = 256


def make_transform(
    resize_size: int = 256,
    out_channels: int = 3,
):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    if out_channels == 1:
        normalize = v2.Normalize(
            mean=(0.485,),
            std=(0.229,),
        )
    else:
        normalize = v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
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
        parts = p.parts
        for token in parts:
            if token in available:
                requested.add(token)

        if p.name in {"train", "val", "valid", "test"} and p.parent.name in available:
            requested.add(p.parent.name)

    return requested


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
    img_in_chan: int


class DataWrapper(Dataset):
    file_list: list[dict]
    training_mode: bool
    acs_num: int
    parallel_factor: int
    file_path_list: list[str]
    qwen_model_path: str
    qwen_max_length: int
    qwen_use_fast: bool
    qwen_tokenizer: "AutoTokenizer | None"
    img_in_chan: int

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
        img_in_chan: int,
    ):
        super().__init__()

        self.file_path_list = file_path
        self.training_mode = training_mode
        self.acs_num = acs_num
        self.parallel_factor = parallel_factor

        self.qwen_model_path = qwen_model_path
        self.qwen_max_length = qwen_max_length
        self.qwen_use_fast = qwen_use_fast
        self.qwen_tokenizer = None
        self.img_in_chan = int(img_in_chan)
        if self.img_in_chan not in {1, 3}:
            raise ValueError(f"img_in_chan must be 1 or 3, got {self.img_in_chan}.")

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
        total_list: list[dict] = []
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

                    instruction = str(
                        record.get("instruction")
                        or record.get("caption")
                        or record.get("default_instruction")
                        or ""
                    )

                    total_list.append(
                        {
                            "image": str(image_path),
                            "label": str(label_path),
                            "instruction": instruction,
                            "task_name": task_name,
                        }
                    )

        if debug_mode:
            if split == "train":
                total_list = total_list[:100]
            else:
                k = min(10, len(total_list))
                total_list = random.sample(total_list, k) if k > 0 else []
        else:
            if split != "train":
                k = min(200, len(total_list))
                total_list = random.sample(total_list, k) if k > 0 else []

        self.file_list = total_list
        self.transform = make_transform(TRANSFORM_RESIZE, out_channels=self.img_in_chan)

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
        sample = self.file_list[idx]

        mode = "L" if self.img_in_chan == 1 else "RGB"
        img = self.transform(Image.open(sample["image"]).convert(mode))
        tgt = self.transform(Image.open(sample["label"]).convert(mode))

        if self.training_mode:
            if random.random() < prob_half:
                img = torch.flip(img, dims=[2])
                tgt = torch.flip(tgt, dims=[2])
            if random.random() < prob_half:
                img = torch.flip(img, dims=[1])
                tgt = torch.flip(tgt, dims=[1])

        if self.qwen_tokenizer is None:
            raise ValueError(
                "qwen_model_path must be set for LLM instruction conditioning."
            )

        instruction = sample["instruction"]
        llm_inputs = self.qwen_tokenizer(
            instruction,
            padding="max_length",
            truncation=True,
            max_length=self.qwen_max_length,
            return_tensors="pt",
        )
        instruction_llm_ids = llm_inputs["input_ids"].squeeze(0).to(torch.long)
        instruction_llm_mask = llm_inputs["attention_mask"].squeeze(0).to(torch.long)

        task_name = sample["task_name"]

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
        img_in_chan=loader_cfg.img_in_chan,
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
