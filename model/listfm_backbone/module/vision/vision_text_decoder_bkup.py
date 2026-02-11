import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _group_norm_count(chans: int) -> int:
    for group in (32, 16, 8, 4, 2, 1):
        if chans % group == 0:
            return group
    return 1


class FiLM(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        out_chans: int,
    ) -> None:
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, out_chans * 2)
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = self.to_scale_shift(cond).chunk(2, dim=-1)
        gamma = gamma.view(cond.shape[0], x.shape[1], 1, 1)
        beta = beta.view(cond.shape[0], x.shape[1], 1, 1)
        return x * (1 + gamma) + beta


class ResidualConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_norm_count(in_ch), in_ch)
        self.norm2 = nn.GroupNorm(_group_norm_count(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.conv1(self.act(self.norm1(x)))
        x = self.conv2(self.act(self.norm2(x)))
        return x + residual


class DownsampleBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
    ) -> None:
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.res = ResidualConvBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res(self.down(x))


class UpsampleBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
    ) -> None:
        super().__init__()
        self.res = ResidualConvBlock(in_ch + skip_ch, out_ch)

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x)


class FlowDownEncoder(nn.Module):
    def __init__(
        self,
        input_chans: int,
        latent_chans: int,
    ) -> None:
        super().__init__()
        c0 = max(32, latent_chans // 8)
        c1 = max(32, latent_chans // 4)
        c2 = max(64, latent_chans // 2)
        c3 = max(96, (latent_chans * 3) // 4)
        c4 = latent_chans
        self.channels = (c0, c1, c2, c3, c4)

        self.stem = nn.Sequential(
            nn.Conv2d(input_chans, c0, kernel_size=3, padding=1),
            ResidualConvBlock(c0, c0),
        )
        self.down1 = DownsampleBlock(c0, c1)
        self.down2 = DownsampleBlock(c1, c2)
        self.down3 = DownsampleBlock(c2, c3)
        self.down4 = DownsampleBlock(c3, c4)

    def forward(self, flow_xt: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s0 = self.stem(flow_xt)   # 512
        s1 = self.down1(s0)       # 256
        s2 = self.down2(s1)       # 128
        s3 = self.down3(s2)       # 64
        latent = self.down4(s3)   # 32
        return latent, [s3, s2, s1, s0]


class ConditionedLatentBlock(nn.Module):
    def __init__(
        self,
        latent_chans: int,
        dino_feature_chans: int,
        cond_dim: int,
        global_cond_dim: int,
        instruction_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.dino_feature_chans = dino_feature_chans
        self.norm = nn.GroupNorm(_group_norm_count(latent_chans), latent_chans)
        self.film = FiLM(cond_dim=cond_dim, out_chans=latent_chans)
        self.dino_proj = nn.Conv2d(dino_feature_chans, latent_chans, kernel_size=1)
        self.global_cond_proj = nn.Linear(global_cond_dim, cond_dim, bias=False)
        self.dino_cond_proj = nn.Linear(latent_chans, cond_dim, bias=False)
        self.fuse = ResidualConvBlock(latent_chans * 2, latent_chans)

        self.instruction_cond_proj = None
        self.instruction_gate = None
        if instruction_dim is not None:
            self.instruction_cond_proj = nn.Linear(instruction_dim, cond_dim, bias=False)
            self.instruction_gate = nn.Linear(instruction_dim, latent_chans)
            nn.init.zeros_(self.instruction_gate.weight)
            nn.init.zeros_(self.instruction_gate.bias)

        self.main_gate = nn.Parameter(torch.zeros(1))

    def _dino_to_bchw(
        self,
        dino_feat: torch.Tensor,
    ) -> torch.Tensor:
        if dino_feat.dim() != 4:
            raise ValueError("Each DINO intermediate feature must be a 4D tensor.")

        if dino_feat.shape[-1] == self.dino_feature_chans:
            dino_feat = dino_feat.permute(0, 3, 1, 2).contiguous()
        elif dino_feat.shape[1] != self.dino_feature_chans:
            raise ValueError(
                f"DINO feature channels mismatch: got {dino_feat.shape}, expected channel {self.dino_feature_chans}."
            )
        return dino_feat

    def forward(
        self,
        x: torch.Tensor,
        dino_feat: torch.Tensor,
        time_emb: torch.Tensor,
        global_cond: torch.Tensor,
        instruction_cond: torch.Tensor | None,
    ) -> torch.Tensor:
        dino_feat = self._dino_to_bchw(dino_feat)
        dino_feat = self.dino_proj(dino_feat)
        if dino_feat.shape[-2:] != x.shape[-2:]:
            dino_feat = F.interpolate(dino_feat, size=x.shape[-2:], mode="bilinear", align_corners=False)

        dino_pooled = torch.mean(dino_feat, dim=(2, 3))
        cond = time_emb + self.dino_cond_proj(dino_pooled) + self.global_cond_proj(global_cond)
        if self.instruction_cond_proj is not None and instruction_cond is not None:
            cond = cond + self.instruction_cond_proj(instruction_cond)

        x_mod = self.film(self.norm(x), cond)
        res = self.fuse(torch.cat([x_mod, dino_feat], dim=1))

        if self.instruction_gate is not None and instruction_cond is not None:
            inst_gate = torch.tanh(self.instruction_gate(instruction_cond)).view(x.shape[0], x.shape[1], 1, 1)
            res = res * (1.0 + 0.25 * inst_gate)

        return x + torch.tanh(self.main_gate) * res


class VisionTextDecoder(nn.Module):
    out_chans: int

    def __init__(
        self,
        out_chans: int = 2,
        encoder_feature_chans: int = 512,
        dino_feature_chans: int = 768,
        feature_chans: int = 64,
        decoder_feature_chans: int | None = None,
        num_pool_layers: int = 5,
        image_width: int = 512,
        instruction_dim: int | None = None,
        input_chans: int | None = None,
        latent_chans: int = 256,
        conditioned_blocks: int = 13,
        checkpoint_blocks: bool = True,
    ) -> None:
        del feature_chans, decoder_feature_chans, num_pool_layers, image_width
        super().__init__()

        self.out_chans = out_chans
        self.input_chans = input_chans if input_chans is not None else out_chans
        self.encoder_feature_chans = encoder_feature_chans
        self.dino_feature_chans = dino_feature_chans
        self.instruction_dim = instruction_dim
        self.conditioned_blocks = conditioned_blocks
        self.checkpoint_blocks = checkpoint_blocks

        self.flow_encoder = FlowDownEncoder(input_chans=self.input_chans, latent_chans=latent_chans)
        c0, c1, c2, c3, c4 = self.flow_encoder.channels

        self.time_mlp = nn.Sequential(
            nn.Linear(1, latent_chans),
            nn.SiLU(inplace=True),
            nn.Linear(latent_chans, latent_chans),
        )

        self.instruction_pool = None
        if instruction_dim is not None:
            self.instruction_pool = nn.Sequential(
                nn.Linear(instruction_dim, instruction_dim),
                nn.SiLU(inplace=True),
                nn.Linear(instruction_dim, 1),
            )

        self.conditioned_layers = nn.ModuleList(
            [
                ConditionedLatentBlock(
                    latent_chans=latent_chans,
                    dino_feature_chans=dino_feature_chans,
                    cond_dim=latent_chans,
                    global_cond_dim=encoder_feature_chans,
                    instruction_dim=instruction_dim,
                )
                for _ in range(conditioned_blocks)
            ]
        )

        self.up4 = UpsampleBlock(in_ch=c4, skip_ch=c3, out_ch=c3)
        self.up3 = UpsampleBlock(in_ch=c3, skip_ch=c2, out_ch=c2)
        self.up2 = UpsampleBlock(in_ch=c2, skip_ch=c1, out_ch=c1)
        self.up1 = UpsampleBlock(in_ch=c1, skip_ch=c0, out_ch=c0)
        self.refine = ResidualConvBlock(c0, c0)
        self.final_fuse = ResidualConvBlock(c0 + (2 * self.input_chans), c0)
        self.recon_head = nn.Conv2d(c0, out_chans, kernel_size=1)

    def _prepare_instruction(
        self,
        instruction: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if instruction is None:
            return None
        if instruction.dim() == 2:
            return instruction
        if instruction.dim() != 3:
            raise ValueError("instruction must be a 2D (B, D) or 3D (B, N, D) tensor.")
        if self.instruction_pool is None:
            raise RuntimeError("instruction_dim must be set when instruction is provided.")
        weights = self.instruction_pool(instruction).squeeze(-1)
        weights = torch.softmax(weights, dim=1)
        return torch.sum(instruction * weights.unsqueeze(-1), dim=1)

    def _prepare_flow_t(
        self,
        flow_t: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if flow_t.dim() == 4:
            flow_t = flow_t.view(batch_size, -1)
        if flow_t.dim() != 2 or flow_t.shape[1] != 1:
            raise ValueError("flow_t must be a (B, 1) or (B, 1, 1, 1) tensor.")
        return flow_t

    def forward(
        self,
        x: torch.Tensor,
        stack_feat: list[torch.Tensor],
        instruction: torch.Tensor | None = None,
        instruction_mask: torch.Tensor | None = None,
        flow_xt: torch.Tensor | None = None,
        flow_t: torch.Tensor | None = None,
        dino_intermediates: list[torch.Tensor] | None = None,
        global_cond: torch.Tensor | None = None,
        original_img: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del stack_feat, instruction_mask

        if x.dim() != 4:
            raise NotImplementedError("x dim should be 4")
        if flow_xt is None or flow_t is None:
            raise ValueError("flow_xt and flow_t must be provided for rectified-flow decoding.")
        if dino_intermediates is None:
            raise ValueError("dino_intermediates must be provided for Decoder V2.")
        if len(dino_intermediates) != self.conditioned_blocks:
            raise ValueError(
                f"Expected {self.conditioned_blocks} DINO intermediate features, got {len(dino_intermediates)}."
            )

        batch_size = x.shape[0]
        instruction_vec = self._prepare_instruction(instruction)

        if global_cond is None:
            global_cond = torch.mean(x, dim=(1, 2))
        if global_cond.dim() == 4:
            global_cond = torch.mean(global_cond, dim=(2, 3))
        if global_cond.dim() != 2:
            raise ValueError("global_cond must be a 2D tensor shaped (B, C).")

        latent, skips = self.flow_encoder(flow_xt)

        flow_t = self._prepare_flow_t(flow_t, batch_size)
        time_emb = self.time_mlp(flow_t.to(dtype=latent.dtype))
        global_cond = global_cond.to(device=latent.device, dtype=latent.dtype)
        if instruction_vec is not None:
            instruction_vec = instruction_vec.to(device=latent.device, dtype=latent.dtype)

        for i, block in enumerate(self.conditioned_layers):
            dino_feat = dino_intermediates[i].to(device=latent.device, dtype=latent.dtype)
            if self.checkpoint_blocks and self.training:
                latent = checkpoint(
                    lambda h, d, t: block(h, d, t, global_cond, instruction_vec),
                    latent,
                    dino_feat,
                    time_emb,
                    use_reentrant=False,
                )
            else:
                latent = block(latent, dino_feat, time_emb, global_cond, instruction_vec)

        output = self.up4(latent, skips[0])
        output = self.up3(output, skips[1])
        output = self.up2(output, skips[2])
        output = self.up1(output, skips[3])
        output = self.refine(output)

        if original_img is None:
            original_img = flow_xt
        original_img = original_img.to(device=flow_xt.device, dtype=flow_xt.dtype)
        if original_img.shape[-2:] != flow_xt.shape[-2:]:
            original_img = F.interpolate(original_img, size=flow_xt.shape[-2:], mode="bilinear", align_corners=False)

        if output.shape[-2:] != flow_xt.shape[-2:]:
            output = F.interpolate(output, size=flow_xt.shape[-2:], mode="bilinear", align_corners=False)
        fused_input = torch.cat([flow_xt, original_img], dim=1)
        output = self.final_fuse(torch.cat([output, fused_input], dim=1))
        return self.recon_head(output)
