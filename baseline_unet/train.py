from __future__ import annotations

import time
import warnings
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.state import PartialState
from accelerate.utils import broadcast_object_list
from accelerate.utils.dataclasses import DistributedDataParallelKwargs
from torch.utils.data import DataLoader

from baseline_unet.core_funcs import (
    NETWORK,
    OPTIM,
    get_learning_rate,
    get_optim,
    save_checkpoint,
    set_optimizer_lr,
    test_part,
    train_epoch,
)
from baseline_unet.data.datawrapper import LoaderConfig, get_data_wrapper_loader
from baseline_unet.model import SimpleUNet
from baseline_unet.params import config
from common.logger import logger, logger_add_handler
from common.utils import call_next_id, separator

warnings.filterwarnings("ignore")


class Trainer:
    run_dir: Path
    network: NETWORK
    train_loader: DataLoader
    train_len: int
    valid_loader: DataLoader
    test_loader: DataLoader
    optim: OPTIM

    def __init__(
        self,
    ) -> None:
        config.init_time = time.time()
        state = PartialState()

        run_dir_obj = [""]
        if state.is_main_process:
            run_dir_obj = [
                str(config.run_dir / f"{call_next_id(config.run_dir):05d}_train")
            ]
        broadcast_object_list(run_dir_obj)
        self.run_dir = Path(run_dir_obj[0])

        self.run_dir.mkdir(parents=True, exist_ok=True)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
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
        self.network = SimpleUNet(
            in_channels=config.unet_in_channels,
            out_channels=config.unet_out_channels,
            base_channels=config.unet_base_channels,
            levels=config.unet_levels,
        )

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("Model Config")
            for key, value in self.network.model_config.items():
                logger.info(f"{key}:{value}")

        loader_cfg_common = dict(
            num_workers=config.num_workers,
            debug_mode=config.debugmode,
            acs_num=config.acs_num,
            parallel_factor=config.parallel_factor,
            data_type=config.data_type,
            subject_num=config.subject_num,
            train_percent=config.train_percent,
            slice_per_subject=config.slice_per_subject,
        )

        train_loader_cfg = LoaderConfig(
            batch=config.train_batch,
            shuffle=True,
            **loader_cfg_common,
        )
        valid_loader_cfg = LoaderConfig(
            batch=config.valid_batch,
            shuffle=False,
            **loader_cfg_common,
        )
        test_loader_cfg = LoaderConfig(
            batch=config.valid_batch,
            shuffle=False,
            **loader_cfg_common,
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
            self.accelerator.init_trackers(config.project_name)

        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("General Config")
            for key, value in vars(config).items():
                logger.info(f"{key}:{value}")

    def _train(
        self,
    ) -> None:
        if self.accelerator.is_main_process:
            logger.info(separator())
            logger.info("Train start")

        best_metric: float = 0.0

        for epoch in range(config.train_epoch):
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
        logger.exception("Fatal error in baseline training entrypoint.")
        raise
