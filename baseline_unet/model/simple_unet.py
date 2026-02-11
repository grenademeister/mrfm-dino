from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F



def _group_norm_count(channels: int) -> int:
    for group in (16, 8, 4, 2, 1):
        if channels % group == 0:
            return group
    return 1


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_norm_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_norm_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.block(x)


@dataclass
class UNetConfig:
    in_channels: int = 1
    out_channels: int = 1
    base_channels: int = 32
    levels: int = 4


class SimpleUNet(nn.Module):
    model_config: dict[str, int]

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        levels: int = 4,
    ) -> None:
        super().__init__()
        if levels < 2:
            raise ValueError("levels must be at least 2")

        self.cfg = UNetConfig(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            levels=levels,
        )
        self.model_config = asdict(self.cfg)

        enc_channels = [base_channels * (2**idx) for idx in range(levels)]

        self.encoder_blocks = nn.ModuleList()
        prev_channels = in_channels
        for channels in enc_channels:
            self.encoder_blocks.append(ConvBlock(prev_channels, channels))
            prev_channels = channels

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        bottleneck_channels = enc_channels[-1] * 2
        self.bottleneck = ConvBlock(enc_channels[-1], bottleneck_channels)

        self.upconvs = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()

        decoder_in = bottleneck_channels
        for skip_channels in reversed(enc_channels):
            self.upconvs.append(
                nn.ConvTranspose2d(decoder_in, skip_channels, kernel_size=2, stride=2)
            )
            self.decoder_blocks.append(
                ConvBlock(skip_channels * 2, skip_channels)
            )
            decoder_in = skip_channels

        self.out_conv = nn.Conv2d(enc_channels[0], out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        skips: list[torch.Tensor] = []

        for enc_block in self.encoder_blocks:
            x = enc_block(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for upconv, dec_block, skip in zip(self.upconvs, self.decoder_blocks, reversed(skips), strict=True):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec_block(x)

        return self.out_conv(x)
