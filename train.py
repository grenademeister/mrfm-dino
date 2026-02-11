import time
import warnings
from dataclasses import asdict
from pathlib import Path
import shutil
import subprocess

import torch
from accelerate import Accelerator
from accelerate.state import PartialState
from accelerate.utils import broadcast_object_list
from accelerate.utils.dataclasses import DistributedDataParallelKwargs
from torch.utils.data import DataLoader

from common.logger import logger, logger_add_handler
from common.utils import call_next_id, separator
from core_funcs import (
    NETWORK,
    OPTIM,
    get_learning_rate,
    get_optim,
    save_checkpoint,
    set_optimizer_lr,
    test_part,
    train_epoch,
)
from datawrapper.datawrapper import LoaderConfig, get_data_wrapper_loader
from model.listfm_backbone import LISTFMConfig
from model.listfm_it import LISTFoundationModelIT, load_from_ckpt as load_it_from_ckpt
from params import config

warnings.filterwarnings("ignore")


def _git_metadata(repo_dir: Path) -> tuple[str, str, str]:
    git_candidates = [
        shutil.which("git"),
        str(Path.home() / ".conda/envs/torchenv/bin/git"),
    ]
    git_bin = next((candidate for candidate in git_candidates if candidate and Path(candidate).exists()), None)
    if git_bin is None:
        return "unknown", "unknown", "unknown"

    def _run_git(args: list[str]) -> str:
        try:
            result = subprocess.run(
                [git_bin, "-C", str(repo_dir), *args],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            return "unknown"
        return result.stdout.strip() if result.stdout else "unknown"

    commit = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    dirty = _run_git(["status", "--porcelain"])
    return commit, branch, "true" if dirty not in {"", "unknown"} else ("unknown" if dirty == "unknown" else "false")


def _model_lora_cfg() -> dict:
    return {
        "dino_lora_cfg": {
            "adapter_path": config.dino_adapter_path or None,
            "lora_r": config.dino_lora_r,
            "lora_alpha": config.dino_lora_alpha,
            "lora_dropout": config.dino_lora_dropout,
            "lora_target_modules": config.dino_lora_target_modules,
            "enabled": not config.freeze_backbone_encoders,
        },
        "qwen_lora_cfg": {
            "adapter_path": config.qwen_adapter_path or None,
            "lora_r": config.qwen_lora_r,
            "lora_alpha": config.qwen_lora_alpha,
            "lora_dropout": config.qwen_lora_dropout,
            "lora_target_modules": config.qwen_lora_target_modules,
            "enabled": not config.freeze_backbone_encoders,
        },
    }


class Trainer:
    run_dir: Path
    network: NETWORK
    train_loader: DataLoader
    train_len: int
    valid_loader: DataLoader
    test_loader: DataLoader
    optim: OPTIM
    resume_ckpt_path: Path | None
    resume_state: dict | None
    start_epoch: int

    @staticmethod
    def _model_cls():
        return LISTFoundationModelIT

    @staticmethod
    def _model_loader():
        return load_it_from_ckpt

    def __init__(
        self,
    ) -> None:
        config.init_time = time.time()
        state = PartialState()

        if config.resume and not config.resume_path:
            raise ValueError("resume is True but resume_path is empty.")

        self.resume_ckpt_path = None
        if config.resume:
            self.resume_ckpt_path = self._resolve_resume_ckpt_path(
                Path(config.resume_path)
            )

        run_dir_obj = [""]
        if state.is_main_process:
            run_dir_obj = [
                str(config.run_dir / f"{call_next_id(config.run_dir):05d}_train")
            ]
        broadcast_object_list(run_dir_obj)
        self.run_dir = Path(run_dir_obj[0])

        self.run_dir.mkdir(parents=True, exist_ok=True)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            log_with=config.log_with,
            project_dir=str(self.run_dir),
            kwargs_handlers=[ddp_kwargs],
        )

        log_path = (
            self.run_dir / "log.log"
            if self.accelerator.is_main_process
            else self.run_dir / f"log_rank{self.accelerator.process_index}.log"
        )
        logger_add_handler(logger, log_path, config.log_lv)

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info(f"Run dir: {self.run_dir}")
            if self.resume_ckpt_path is not None:
                logger.info(f"Init checkpoint: {self.resume_ckpt_path}")

        self.resume_state = None
        self.start_epoch = 0

    def _resolve_run_dir(
        self,
        ckpt_path: Path,
    ) -> Path:
        if ckpt_path.parent.name == "checkpoints":
            return ckpt_path.parent.parent
        return ckpt_path.parent

    def _resolve_resume_ckpt_path(
        self,
        resume_path: Path,
    ) -> Path:
        if resume_path.is_file():
            return resume_path
        if not resume_path.is_dir():
            raise FileNotFoundError(f"Resume path {resume_path} does not exist.")

        ckpt_dir = (
            resume_path / "checkpoints"
            if (resume_path / "checkpoints").is_dir()
            else resume_path
        )
        latest_ckpt = ckpt_dir / "checkpoint_latest.ckpt"
        if latest_ckpt.exists():
            return latest_ckpt

        best_ckpt = ckpt_dir / "checkpoint_best.ckpt"
        if best_ckpt.exists():
            return best_ckpt

        candidates = list(ckpt_dir.glob("checkpoint_*.ckpt"))
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

        def _epoch_from_name(path: Path) -> int | None:
            stem = path.stem
            if "_" not in stem:
                return None
            suffix = stem.split("_", 1)[1]
            return int(suffix) if suffix.isdigit() else None

        numeric = [
            (epoch, path)
            for path in candidates
            if (epoch := _epoch_from_name(path)) is not None
        ]
        if numeric:
            numeric.sort(key=lambda x: x[0])
            return numeric[-1][1]

        candidates.sort(key=lambda p: p.stat().st_mtime)
        return candidates[-1]

    def _normalize_state_dict(
        self,
        state_dict: dict,
    ) -> dict:
        if any(key.startswith("module.") for key in state_dict):
            return {key[7:]: value for key, value in state_dict.items()}
        return state_dict

    def __call__(
        self,
    ) -> None:
        try:
            self._set_data()
            self._set_network()
            self._train()
        finally:
            self.accelerator.end_training()

    def _set_data(
        self,
    ) -> None:
        if config.resume:
            if self.resume_ckpt_path is None:
                raise ValueError("resume is True but resume_ckpt_path is not set.")
            self.resume_state = torch.load(
                self.resume_ckpt_path,
                map_location="cpu",
                weights_only=False,
            )
            stored_epoch = self.resume_state.get("epoch")
            if stored_epoch is not None:
                self.start_epoch = int(stored_epoch) + 1

            listfmconfig = LISTFMConfig.from_dict(self.resume_state["model_config"])
            listfmconfig.text_enc_pretrained = None
            listfmconfig.img_in_chan = 1
            listfmconfig.decoder_version = config.decoder_version
            listfmconfig.decoder_latent_channels = config.decoder_latent_channels
            self.network = self._model_cls()(
                listfmconfig,
                use_vision_decoder=True,
                dino_model_name=config.dino_model_name,
                dino_input_is_normalized=config.dino_input_is_normalized,
                qwen_model_path=config.qwen_model_path,
                qwen_dtype=config.qwen_dtype,
                **_model_lora_cfg(),
            )
            state_dict = self._normalize_state_dict(
                self.resume_state["model_state_dict"]
            )
            self.network.load_state_dict(state_dict, strict=False)
        else:
            self.network = self._model_loader()(
                ckpt_path=Path(config.pretrained),
                from_scratch=config.from_scratch,
                use_vision_decoder=True,
                use_vision_decoder_weights=True,
                dino_model_name=config.dino_model_name,
                dino_input_is_normalized=config.dino_input_is_normalized,
                qwen_model_path=config.qwen_model_path,
                qwen_dtype=config.qwen_dtype,
                decoder_version=config.decoder_version,
                decoder_latent_channels=config.decoder_latent_channels,
                **_model_lora_cfg(),
            )

        if not config.grad_encoder:
            for param in self.network.vision_encoder.parameters():
                param.requires_grad_(False)
        if not config.use_bottleneck:
            for param in self.network.bottleneck.parameters():
                param.requires_grad_(False)

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("Model Config")
            config_dict = asdict(self.network.listfmconfig)
            for k in config_dict:
                logger.info(f"{k}:{config_dict[k]}")

        loader_cfg_common = dict(
            num_workers=config.num_workers,
            debug_mode=config.debugmode,
            acs_num=config.acs_num,
            parallel_factor=config.parallel_factor,
            data_type=config.data_type,
            subject_num=config.subject_num,
            train_percent=config.train_percent,
            slice_per_subject=config.slice_per_subject,
            qwen_model_path=config.qwen_model_path,
            qwen_max_length=config.qwen_max_length,
            qwen_use_fast=config.qwen_use_fast,
        )

        train_loader_cfg = LoaderConfig(
            batch=config.train_batch, shuffle=config.train_shuffle, **loader_cfg_common
        )
        valid_loader_cfg = LoaderConfig(
            batch=config.valid_batch, shuffle=False, **loader_cfg_common
        )
        test_loader_cfg = LoaderConfig(
            batch=config.valid_batch, shuffle=False, **loader_cfg_common
        )

        self.train_loader, _, self.train_len = get_data_wrapper_loader(
            file_path=config.train_dataset,
            training_mode=True,
            loader_cfg=train_loader_cfg,
            split="train",
        )
        self.valid_loader, _, valid_len = get_data_wrapper_loader(
            file_path=config.valid_dataset,
            training_mode=False,
            loader_cfg=valid_loader_cfg,
            split="valid",
        )
        self.test_loader, _, test_len = get_data_wrapper_loader(
            file_path=config.test_dataset,
            training_mode=False,
            loader_cfg=test_loader_cfg,
            split="test",
        )

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info(f"Train dataset length : {self.train_len}")
            logger.info(f"Valid dataset length : {valid_len}")
            logger.info(f"Test dataset length : {test_len}")

    def _set_network(
        self,
    ) -> None:
        self.optim = get_optim(
            network=self.network,
            optimizer=config.optimizer,
        )
        if config.resume and self.resume_state is not None:
            optim_state = self.resume_state.get("optim_state_dict")
            if optim_state is not None:
                try:
                    self.optim.load_state_dict(optim_state)
                except ValueError as err:
                    if self.accelerator.is_main_process:
                        logger.warning(
                            f"Skipping optimizer state load due to param-group mismatch: {err}. "
                            "Continuing with freshly initialized optimizer state."
                        )

        (
            self.network,
            self.optim,
            self.train_loader,
            self.valid_loader,
            self.test_loader,
        ) = self.accelerator.prepare(
            self.network,
            self.optim,
            self.train_loader,
            self.valid_loader,
            self.test_loader,
        )

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            if config.resume:
                logger.info("Resume mode: loaded checkpoint state into a new run dir.")
            self.accelerator.init_trackers(
                config.project_name,
            )

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("General Config")
            config_dict = asdict(config)
            for k in config_dict:
                logger.info(f"{k}:{config_dict[k]}")
            commit, branch, dirty = _git_metadata(Path(__file__).resolve().parent)
            logger.info(f"git_branch:{branch}")
            logger.info(f"git_commit:{commit}")
            logger.info(f"git_dirty:{dirty}")
            if config.freeze_backbone_encoders:
                logger.warning(
                    "freeze_backbone_encoders=True disables LoRA adapters for DINO/Qwen."
                )
                logger.warning(
                    "Qwen projection remains trainable."
                )

    def _train(
        self,
    ) -> None:
        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("Train start")

        best_metric: float = 0.0
        start_epoch = self.start_epoch
        if config.resume and start_epoch > 0 and self.accelerator.is_main_process:
            logger.info(f"Resume start epoch: {start_epoch}")

        for epoch in range(start_epoch, config.train_epoch):
            lr_epoch = get_learning_rate(
                epoch=epoch,
                lr=config.lr,
                lr_decay=config.lr_decay,
                lr_tol=config.lr_tol,
            )
            self.optim = set_optimizer_lr(optimizer=self.optim, learning_rate=lr_epoch)
            if self.accelerator.is_main_process:
                logger.info(separator())
                logger.info(f"Epoch: {epoch}")
                logger.info(f"Learning rate: {lr_epoch:0.3e}")
                self.accelerator.log({"train/lr": lr_epoch}, step=epoch)

            if config.test_run_steps > 0:
                train_epoch(
                    accelerator=self.accelerator,
                    train_loader=self.train_loader,
                    train_len=self.train_len,
                    network=self.network,
                    optim=self.optim,
                    epoch=epoch,
                    tb_log_batch=config.tb_log_batch,
                    max_steps=config.test_run_steps,
                )
                self._valid(epoch=epoch, max_batches=1)
                if self.accelerator.is_main_process:
                    logger.info(
                        f"Test run completed with {config.test_run_steps} train steps + 1 valid batch."
                    )
                return

            train_epoch(
                accelerator=self.accelerator,
                train_loader=self.train_loader,
                train_len=self.train_len,
                network=self.network,
                optim=self.optim,
                epoch=epoch,
                tb_log_batch=config.tb_log_batch,
            )

            save_checkpoint(
                network=self.network,
                accelerator=self.accelerator,
                run_dir=self.run_dir,
                checkpoint_name="latest",
                optim=self.optim,
                epoch_idx=epoch,
            )

            if epoch < config.valid_tol:
                continue

            primary_metric = None
            if epoch % config.valid_interval == 0:
                primary_metric = self._valid(epoch)
                self._test(epoch)

            if (
                self.accelerator.is_main_process
                and primary_metric is not None
                and primary_metric > best_metric
            ):
                best_metric = primary_metric
                logger.success("Best model renew")
                save_checkpoint(
                    network=self.network,
                    accelerator=self.accelerator,
                    run_dir=self.run_dir,
                    checkpoint_name="best",
                    optim=self.optim,
                    epoch_idx=epoch,
                )

    def _valid(
        self,
        epoch: int,
        max_batches: int | None = None,
    ) -> float:
        if self.accelerator.is_main_process:
            logger.info("Valid")
        with torch.no_grad():
            primary_metric = test_part(
                accelerator=self.accelerator,
                epoch=epoch,
                data_loader=self.valid_loader,
                network=self.network,
                run_dir=self.run_dir,
                save_val=False,
                tb_prefix="valid",
                max_batches=max_batches,
            )
        return primary_metric

    def _test(
        self,
        epoch: int,
    ) -> None:
        if self.accelerator.is_main_process:
            logger.info("Test")
        with torch.no_grad():
            test_part(
                accelerator=self.accelerator,
                epoch=epoch,
                data_loader=self.test_loader,
                network=self.network,
                run_dir=self.run_dir,
                save_val=config.save_val,
                tb_prefix="test",
            )


if __name__ == "__main__":
    try:
        trainer = Trainer()
        trainer()
    except Exception:
        logger.exception("Fatal error in training entrypoint.")
        raise
