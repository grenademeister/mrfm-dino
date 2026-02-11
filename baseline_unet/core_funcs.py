from __future__ import annotations

import math
import os
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator
from scipy.io import savemat
from torch import Tensor
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader

from baseline_unet.data.datawrapper import DataKey
from baseline_unet.model.simple_unet import SimpleUNet
from baseline_unet.params import config
from common.logger import logger
from common.metric import calculate_psnr, calculate_ssim

NETWORK = SimpleUNet
OPTIM = Adam | AdamW


def get_optim(
    network: NETWORK,
    optimizer: str,
) -> OPTIM:
    trainable_params = [param for param in network.parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters found for optimizer.")
    if optimizer == "adam":
        return Adam(trainable_params, betas=(0.9, 0.99))
    if optimizer == "adamw":
        return AdamW(trainable_params, betas=(0.9, 0.99), weight_decay=0.0)
    raise KeyError("optimizer not matched")


def get_loss_func(
    loss_model: str,
):
    if loss_model == "l1":
        return torch.nn.L1Loss(reduction="none")
    if loss_model == "l2":
        return torch.nn.MSELoss(reduction="none")
    raise KeyError("loss func not matched")


def get_learning_rate(
    epoch: int,
    lr: float,
    lr_decay: float,
    lr_tol: int,
) -> float:
    if config.lr_schedule == "exp":
        factor = epoch - lr_tol if lr_tol < epoch else 0
        return lr * (lr_decay**factor)
    if config.lr_schedule != "cosine_warmup":
        raise KeyError(f"lr_schedule not matched: {config.lr_schedule}")

    min_lr = config.lr_min
    max_lr = lr
    max_lr_final = config.lr_max_final
    warmup_epochs = max(0, int(config.lr_warmup_epochs))
    total_epochs = max(1, int(config.train_epoch))

    if warmup_epochs > 0 and epoch < warmup_epochs:
        warmup_progress = (epoch + 1) / warmup_epochs
        return min_lr + (max_lr - min_lr) * warmup_progress

    steps_after_warmup = max(1, total_epochs - warmup_epochs - 1)
    progress = (epoch - warmup_epochs) / steps_after_warmup
    progress = min(1.0, max(0.0, progress))

    current_max = max_lr + (max_lr_final - max_lr) * progress
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (current_max - min_lr) * cosine


def set_optimizer_lr(
    optimizer: OPTIM,
    learning_rate: float,
) -> OPTIM:
    for param_group in optimizer.param_groups:
        param_group["lr"] = learning_rate
    return optimizer


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = float(sum(values) / len(values))
    if len(values) <= 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(max(var, 0.0))


def save_checkpoint(
    network: NETWORK,
    accelerator: Accelerator,
    run_dir: Path,
    checkpoint_name: str,
    optim: OPTIM | None = None,
    epoch_idx: int | None = None,
) -> None:
    if not accelerator.is_main_process:
        return

    os.makedirs(run_dir / "checkpoints", exist_ok=True)
    model = accelerator.unwrap_model(network)
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": dict(model.model_config),
        "epoch": epoch_idx,
        "optim_state_dict": optim.state_dict() if optim is not None else None,
    }
    accelerator.save(payload, run_dir / f"checkpoints/checkpoint_{checkpoint_name}.ckpt")


def save_result_to_mat(
    test_dir: Path,
    batch_cnt: int,
    tensor_dict: dict[str, Tensor | None],
    img_cnt: int,
) -> None:
    os.makedirs(test_dir, exist_ok=True)
    if batch_cnt == 0:
        return

    for i in range(batch_cnt):
        save_dict = {}
        for key, value in tensor_dict.items():
            if value is not None:
                save_dict[key] = value.cpu().detach().numpy()[i, ...]
        idx = img_cnt + i + 1
        savemat(f"{test_dir}/{idx}_res.mat", save_dict)


def _prepare_batch(
    data: tuple[Tensor, Tensor, list[str]] | list,
    device: torch.device,
) -> tuple[Tensor, Tensor, list[str]]:
    input_img = data[DataKey.Input].to(device)
    label = data[DataKey.Label].to(device)
    task_names = list(data[DataKey.TaskName])
    return input_img, label, task_names


def _metric_ready_tensors(
    output: Tensor,
    label: Tensor,
) -> tuple[Tensor, Tensor]:
    if output.shape[1] > 2:
        output = torch.mean(output, dim=1, keepdim=True)
        label = torch.mean(label, dim=1, keepdim=True)
    return output, label


def train_epoch(
    accelerator: Accelerator,
    train_loader: DataLoader,
    train_len: int,
    network: NETWORK,
    optim: OPTIM,
    epoch: int,
    tb_log_batch: bool = False,
    max_steps: int | None = None,
) -> dict[str, float]:
    del train_len
    loss_func = get_loss_func(config.loss_model)
    network.train()

    local_losses: list[float] = []
    total_batches = len(train_loader)
    step_count = 0

    for batch_idx, data in enumerate(train_loader):
        if max_steps is not None and step_count >= max_steps:
            break

        input_img, label, _task_names = _prepare_batch(data, accelerator.device)

        with accelerator.accumulate(network):
            optim.zero_grad()
            output = network(input_img)

            loss_map = loss_func(output, label)
            reduce_dims = tuple(range(1, loss_map.dim()))
            loss = torch.mean(loss_map, dim=reduce_dims, keepdim=True)
            loss_mean = torch.mean(loss)

            accelerator.backward(loss_mean)
            optim.step()

        gathered = accelerator.gather_for_metrics(loss.detach().view(-1))
        if accelerator.is_main_process:
            local_losses.extend(gathered.cpu().tolist())
            if tb_log_batch:
                global_step = epoch * max(total_batches, 1) + batch_idx
                batch_loss = float(gathered.float().mean().cpu().item()) if gathered.numel() > 0 else 0.0
                accelerator.log({"train/loss_batch": batch_loss}, step=global_step)

        step_count += 1

    loss_mean_epoch, loss_std_epoch = _mean_std(local_losses)
    if accelerator.is_main_process:
        logger.info(f"train/loss: {loss_mean_epoch:0.3e} + {loss_std_epoch:0.3e}")
        accelerator.log(
            {
                "train/loss_epoch": loss_mean_epoch,
                "train/loss_std": loss_std_epoch,
            },
            step=epoch,
        )

    return {
        "loss": loss_mean_epoch,
        "loss_std": loss_std_epoch,
        "steps": float(step_count),
    }


def test_part(
    accelerator: Accelerator,
    epoch: int,
    data_loader: DataLoader,
    network: NETWORK,
    run_dir: Path,
    save_val: bool,
    tb_prefix: str = "valid",
    max_batches: int | None = None,
) -> float:
    loss_func = get_loss_func(config.loss_model)
    network.eval()

    overall_values: dict[str, list[float]] = defaultdict(list)
    local_task_records: list[tuple[str, float, float, float]] = []

    img_cnt = 0
    for batch_idx, data in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        input_img, label, task_names = _prepare_batch(data, accelerator.device)

        with torch.no_grad():
            output = network(input_img)

        loss_map = loss_func(output, label)
        reduce_dims = tuple(range(1, loss_map.dim()))
        loss = torch.mean(loss_map, dim=reduce_dims, keepdim=True)
        metric_output, metric_label = _metric_ready_tensors(output, label)
        psnr = calculate_psnr(metric_output, metric_label)
        ssim = calculate_ssim(metric_output, metric_label)

        gathered_loss = accelerator.gather_for_metrics(loss.detach().view(-1))
        gathered_psnr = accelerator.gather_for_metrics(psnr.detach().view(-1))
        gathered_ssim = accelerator.gather_for_metrics(ssim.detach().view(-1))

        if accelerator.is_main_process:
            overall_values["loss"].extend(gathered_loss.cpu().tolist())
            overall_values["psnr"].extend(gathered_psnr.cpu().tolist())
            overall_values["ssim"].extend(gathered_ssim.cpu().tolist())

        for i, task_name in enumerate(task_names):
            local_task_records.append(
                (
                    task_name,
                    float(loss[i].detach().cpu().item()),
                    float(psnr[i].detach().cpu().item()),
                    float(ssim[i].detach().cpu().item()),
                )
            )

        if save_val and accelerator.is_main_process and img_cnt <= config.save_max_idx:
            save_result_to_mat(
                test_dir=run_dir / f"test/ep_{epoch}",
                batch_cnt=input_img.shape[0],
                tensor_dict={
                    "input": input_img,
                    "out": output,
                    "label": label,
                },
                img_cnt=img_cnt,
            )
        img_cnt += input_img.shape[0]

    task_records = local_task_records
    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        gathered_records: list[list[tuple[str, float, float, float]] | None] = [None] * accelerator.num_processes
        dist.all_gather_object(gathered_records, local_task_records)
        task_records = []
        for records in gathered_records:
            if records:
                task_records.extend(records)

    task_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    if accelerator.is_main_process:
        for task_name, loss_val, psnr_val, ssim_val in task_records:
            task_values[task_name]["loss"].append(loss_val)
            task_values[task_name]["psnr"].append(psnr_val)
            task_values[task_name]["ssim"].append(ssim_val)

        logger.info("=" * 80)
        logger.info(f"{tb_prefix.capitalize()} Overall Metrics")
        for key in ("loss", "psnr", "ssim"):
            mean, std = _mean_std(overall_values[key])
            logger.info(f"{tb_prefix}/{key}: {mean:0.3e} + {std:0.3e}")
            accelerator.log(
                {
                    f"{tb_prefix}/{key}": mean,
                    f"{tb_prefix}/{key}_std": std,
                },
                step=epoch,
            )

        if task_values:
            logger.info("Task-specific Metrics")
            for task_name in sorted(task_values.keys()):
                logger.info(f"--- {task_name} ---")
                for key in ("loss", "psnr", "ssim"):
                    mean, std = _mean_std(task_values[task_name][key])
                    logger.info(f"{tb_prefix}/{task_name}/{key}: {mean:0.3e} + {std:0.3e}")
                    accelerator.log(
                        {
                            f"{tb_prefix}/{task_name}/{key}": mean,
                            f"{tb_prefix}/{task_name}/{key}_std": std,
                        },
                        step=epoch,
                    )
        logger.info("=" * 80)

    return _mean_std(overall_values["psnr"])[0]
