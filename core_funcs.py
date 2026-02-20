import math
import os
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator
from scipy.io import savemat
from torch import Tensor
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader

from common.logger import logger
from common.metric import calculate_psnr, calculate_ssim
from datawrapper.datawrapper import DataKey
from model.listfm_it import LISTFoundationModelIT
from params import config

NETWORK = LISTFoundationModelIT
OPTIM = Adam | AdamW
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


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


def sample_flow_t(
    batch: int,
    device: torch.device,
) -> Tensor:
    t = torch.rand(batch, 1, 1, 1, device=device)
    if config.flow_t_min != 0.0 or config.flow_t_max != 1.0:
        t = t * (config.flow_t_max - config.flow_t_min) + config.flow_t_min
    return t


def make_flow_pair(
    label: Tensor,
    t: Tensor,
) -> tuple[Tensor, Tensor]:
    x0 = torch.randn_like(label) * config.flow_noise_std
    xt = (1.0 - t) * x0 + t * label
    v = label - x0
    return v, xt


def rectified_flow_sample(
    model: NETWORK,
    img: Tensor,
    instruction_llm_ids: Tensor,
    instruction_llm_mask: Tensor | None = None,
    steps: int | None = None,
    t_eps: float | None = None,
) -> Tensor:
    steps = max(1, int(config.flow_eval_steps if steps is None else steps))
    t_eps = config.flow_eval_eps if t_eps is None else t_eps
    s = torch.linspace(0.0, 1.0, steps + 1, device=img.device)
    t_vals = 0.5 - 0.5 * torch.cos(math.pi * s)
    z = torch.randn_like(img) * config.flow_noise_std

    for i in range(steps):
        t = t_vals[i].view(1, 1, 1, 1).expand(img.shape[0], 1, 1, 1)
        t_next = t_vals[i + 1].view(1, 1, 1, 1).expand(img.shape[0], 1, 1, 1)
        v_pred = model(
            img=img,
            instruction_llm_ids=instruction_llm_ids,
            instruction_llm_mask=instruction_llm_mask,
            grad_encoder=config.grad_encoder,
            flow_xt=z,
            flow_t=t.view(img.shape[0], 1),
        )
        z = z + (t_next - t) * v_pred

    return z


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


def _get_tb_writer(accelerator: Accelerator):
    try:
        tb_tracker = accelerator.get_tracker("tensorboard", unwrap=True)
    except TypeError:
        tb_tracker = accelerator.get_tracker("tensorboard")
    except Exception:
        return None

    if tb_tracker is None:
        return None
    if hasattr(tb_tracker, "add_image"):
        return tb_tracker
    return getattr(tb_tracker, "writer", None)


def _normalize_for_tb_image(tensor: Tensor) -> Tensor:
    data = tensor.detach().float().cpu()
    if data.ndim == 3:
        data = data.unsqueeze(1)
    mins = data.amin(dim=(1, 2, 3), keepdim=True)
    maxs = data.amax(dim=(1, 2, 3), keepdim=True)
    denom = (maxs - mins).clamp_min(1e-6)
    return (data - mins) / denom


def _log_test_images_to_tb(
    writer,
    tb_prefix: str,
    epoch: int,
    input_img: Tensor,
    output: Tensor,
    label: Tensor,
    start_idx: int,
    max_images: int,
) -> int:
    if writer is None or max_images <= 0:
        return 0

    input_norm = _normalize_for_tb_image(input_img)
    output_norm = _normalize_for_tb_image(output)
    label_norm = _normalize_for_tb_image(label)
    batch = min(max_images, input_norm.shape[0])

    for i in range(batch):
        panel = torch.cat((input_norm[i], output_norm[i], label_norm[i]), dim=-1)
        writer.add_image(
            f"{tb_prefix}/sample_{start_idx + i:03d}_input_output_label",
            panel,
            global_step=epoch,
        )
    return batch


def _log_logfile_tail_to_tb(
    writer,
    run_dir: Path,
    tb_prefix: str,
    epoch: int,
) -> None:
    if writer is None or config.tb_log_tail_lines <= 0:
        return

    log_path = run_dir / "log.log"
    if not log_path.exists():
        return

    with open(log_path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    if not lines:
        return

    tail = lines[-config.tb_log_tail_lines :]
    clean_text = "".join(ANSI_ESCAPE_RE.sub("", line) for line in tail).strip()
    if clean_text:
        writer.add_text(f"{tb_prefix}/log_tail", clean_text, global_step=epoch)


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
    trainable_param_names = {
        name for name, param in model.named_parameters() if param.requires_grad
    }
    model_state_dict = {}
    for name, value in model.state_dict().items():
        if name not in trainable_param_names:
            continue
        if name.startswith("vision_encoder.encoder.") and "lora_" not in name.lower():
            continue
        if (
            name.startswith("qwen_instruction_encoder.model.")
            and "lora_" not in name.lower()
        ):
            continue
        model_state_dict[name] = value
    payload = {
        "model_state_dict": model_state_dict,
        "model_config": asdict(model.listfmconfig),
        "epoch": epoch_idx,
        "optim_state_dict": optim.state_dict() if optim is not None else None,
    }
    accelerator.save(
        payload, run_dir / f"checkpoints/checkpoint_{checkpoint_name}.ckpt"
    )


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
    data: dict[DataKey, Tensor | str],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, list[str]]:
    input_img = data[DataKey.Input].to(device)
    label = data[DataKey.Label].to(device)
    instruction_llm_ids = data[DataKey.InstructionLLMIds].to(device)
    instruction_llm_mask = data[DataKey.InstructionLLMAttention].to(device)
    task_names = list(data[DataKey.TaskName])
    return input_img, label, instruction_llm_ids, instruction_llm_mask, task_names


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

        input_img, label, instruction_llm_ids, instruction_llm_mask, _task_names = (
            _prepare_batch(data, accelerator.device)
        )

        with accelerator.accumulate(network):
            optim.zero_grad()
            img_cnt_minibatch = input_img.shape[0]
            flow_t = sample_flow_t(batch=img_cnt_minibatch, device=accelerator.device)
            flow_v, flow_xt = make_flow_pair(label=label, t=flow_t)

            output = network(
                img=input_img,
                instruction_llm_ids=instruction_llm_ids,
                instruction_llm_mask=instruction_llm_mask,
                grad_encoder=config.grad_encoder,
                flow_xt=flow_xt,
                flow_t=flow_t.view(img_cnt_minibatch, 1),
            )
            loss = torch.mean(loss_func(output, flow_v), dim=(1, 2, 3), keepdim=True)
            loss_mean = torch.mean(loss)

            accelerator.backward(loss_mean)
            optim.step()

        gathered = accelerator.gather_for_metrics(loss.detach().view(-1))
        if accelerator.is_main_process:
            local_losses.extend(gathered.cpu().tolist())
            if tb_log_batch:
                global_step = epoch * max(total_batches, 1) + batch_idx
                batch_loss = (
                    float(gathered.float().mean().cpu().item())
                    if gathered.numel() > 0
                    else 0.0
                )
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
    tb_writer = _get_tb_writer(accelerator) if accelerator.is_main_process else None
    tb_logged_images = 0

    img_cnt = 0
    for batch_idx, data in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        input_img, label, instruction_llm_ids, instruction_llm_mask, task_names = (
            _prepare_batch(data, accelerator.device)
        )

        with torch.no_grad():
            output = rectified_flow_sample(
                model=network,
                img=input_img,
                instruction_llm_ids=instruction_llm_ids,
                instruction_llm_mask=instruction_llm_mask,
            )

        loss = torch.mean(loss_func(output, label), dim=(1, 2, 3), keepdim=True)
        psnr = calculate_psnr(output, label)
        ssim = calculate_ssim(output, label)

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
        if (
            accelerator.is_main_process
            and tb_prefix == "test"
            and config.tb_test_image_count > tb_logged_images
        ):
            remaining = config.tb_test_image_count - tb_logged_images
            tb_logged_images += _log_test_images_to_tb(
                writer=tb_writer,
                tb_prefix=tb_prefix,
                epoch=epoch,
                input_img=input_img,
                output=output,
                label=label,
                start_idx=tb_logged_images,
                max_images=remaining,
            )
        img_cnt += input_img.shape[0]

    task_records = local_task_records
    if accelerator.num_processes > 1 and dist.is_available() and dist.is_initialized():
        gathered_records: list[list[tuple[str, float, float, float]] | None] = [
            None
        ] * accelerator.num_processes
        dist.all_gather_object(gathered_records, local_task_records)
        task_records = []
        for records in gathered_records:
            if records:
                task_records.extend(records)

    task_values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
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
                    logger.info(
                        f"{tb_prefix}/{task_name}/{key}: {mean:0.3e} + {std:0.3e}"
                    )
                    accelerator.log(
                        {
                            f"{tb_prefix}/{task_name}/{key}": mean,
                            f"{tb_prefix}/{task_name}/{key}_std": std,
                        },
                        step=epoch,
                    )
        if tb_prefix == "test":
            _log_logfile_tail_to_tb(
                writer=tb_writer,
                run_dir=run_dir,
                tb_prefix=tb_prefix,
                epoch=epoch,
            )
        logger.info("=" * 80)

    return _mean_std(overall_values["psnr"])[0]
