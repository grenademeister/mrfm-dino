import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _group_norm_count(chans: int) -> int:
    for group in (32, 16, 8, 4, 2, 1):
        if chans % group == 0:
            return group
    return 1


class ConditionedResidualBlock(nn.Module):
    def __init__(
        self,
        hidden_chans: int,
        dino_feature_chans: int,
    ) -> None:
        super().__init__()
        self.dino_feature_chans = dino_feature_chans
        self.norm1 = nn.GroupNorm(_group_norm_count(hidden_chans), hidden_chans)
        self.norm2 = nn.GroupNorm(_group_norm_count(hidden_chans), hidden_chans)
        self.act = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(hidden_chans, hidden_chans, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_chans, hidden_chans, kernel_size=3, padding=1)
        self.dino_proj = nn.Conv2d(dino_feature_chans, hidden_chans, kernel_size=1)
        self.film = nn.Linear(hidden_chans, hidden_chans * 2)
        self.dino_gate = nn.Parameter(torch.zeros(1))
        self.film_gate = nn.Parameter(torch.zeros(1))

    def _to_bchw(self, dino_feat: torch.Tensor) -> torch.Tensor:
        if dino_feat.dim() != 4:
            raise ValueError("Each DINO intermediate feature must be a 4D tensor.")
        if dino_feat.shape[1] == self.dino_feature_chans:
            return dino_feat
        if dino_feat.shape[-1] == self.dino_feature_chans:
            return dino_feat.permute(0, 3, 1, 2).contiguous()
        raise ValueError(
            f"DINO feature channels mismatch: got {dino_feat.shape}, expected channel {self.dino_feature_chans}."
        )

    def forward(
        self,
        x: torch.Tensor,
        dino_feat: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        dino_feat = self._to_bchw(dino_feat)
        dino_feat = self.dino_proj(dino_feat)
        if dino_feat.shape[-2:] != x.shape[-2:]:
            dino_feat = F.interpolate(dino_feat, size=x.shape[-2:], mode="bilinear", align_corners=False)

        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma.view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)
        dino_scale = torch.tanh(self.dino_gate)
        film_scale = torch.tanh(self.film_gate)

        h = self.norm1(x + dino_scale * dino_feat)
        h = h * (1.0 + film_scale * gamma) + film_scale * beta
        h = self.conv1(self.act(h))
        h = self.conv2(self.act(self.norm2(h)))
        return x + h


class VisionTextDecoder(nn.Module):
    out_chans: int

    def __init__(
        self,
        out_chans: int = 1,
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
        del out_chans, encoder_feature_chans, feature_chans, decoder_feature_chans, num_pool_layers, image_width, input_chans
        super().__init__()

        hidden_chans = max(32, int(latent_chans))
        self.out_chans = 1
        self.dino_feature_chans = dino_feature_chans
        self.instruction_dim = instruction_dim
        self.conditioned_blocks = int(conditioned_blocks)
        self.checkpoint_blocks = checkpoint_blocks

        self.stem = nn.Conv2d(2, hidden_chans, kernel_size=3, padding=1)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden_chans),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_chans, hidden_chans),
        )
        self.instruction_proj = nn.Linear(instruction_dim, hidden_chans, bias=False) if instruction_dim is not None else None
        self.instruction_pool = None
        if instruction_dim is not None:
            self.instruction_pool = nn.Sequential(
                nn.Linear(instruction_dim, instruction_dim),
                nn.SiLU(inplace=True),
                nn.Linear(instruction_dim, 1),
            )

        self.blocks = nn.ModuleList(
            [
                ConditionedResidualBlock(
                    hidden_chans=hidden_chans,
                    dino_feature_chans=dino_feature_chans,
                )
                for _ in range(self.conditioned_blocks)
            ]
        )
        self.to_two_chans = nn.Conv2d(hidden_chans, 2, kernel_size=1)
        self.to_one_chan = nn.Conv2d(2, 1, kernel_size=1)

    def _prepare_instruction(self, instruction: torch.Tensor | None) -> torch.Tensor | None:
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

    def _prepare_flow_t(self, flow_t: torch.Tensor, batch_size: int) -> torch.Tensor:
        if flow_t.dim() == 1:
            flow_t = flow_t.view(batch_size, 1)
        if flow_t.dim() == 4:
            flow_t = flow_t.view(batch_size, -1)
        if flow_t.dim() != 2 or flow_t.shape[1] != 1:
            raise ValueError("flow_t must be a (B, 1) or (B, 1, 1, 1) tensor.")
        return flow_t

    def _select_dino_features(self, dino_intermediates: list[torch.Tensor]) -> list[torch.Tensor]:
        if len(dino_intermediates) < self.conditioned_blocks:
            raise ValueError(
                f"Expected at least {self.conditioned_blocks} DINO intermediate features, got {len(dino_intermediates)}."
            )
        return dino_intermediates[-self.conditioned_blocks :]

    def forward(
        self,
        flow_xt: torch.Tensor,
        img: torch.Tensor,
        dino_intermediates: list[torch.Tensor],
        flow_t: torch.Tensor,
        instruction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if flow_xt.dim() != 4 or img.dim() != 4:
            raise ValueError("flow_xt and img must be 4D tensors.")
        if flow_xt.shape[1] != 1 or img.shape[1] != 1:
            raise ValueError(
                f"Simplified decoder only supports single-channel inputs, got flow_xt={flow_xt.shape[1]}, img={img.shape[1]}."
            )
        if flow_xt.shape[0] != img.shape[0]:
            raise ValueError("flow_xt and img must have the same batch size.")

        if img.shape[-2:] != flow_xt.shape[-2:]:
            img = F.interpolate(img, size=flow_xt.shape[-2:], mode="bilinear", align_corners=False)
        dino_feats = self._select_dino_features(dino_intermediates=dino_intermediates)

        x = torch.cat([flow_xt, img], dim=1)
        x = self.stem(x)

        flow_t = self._prepare_flow_t(flow_t=flow_t, batch_size=x.shape[0]).to(device=x.device, dtype=x.dtype)
        time_cond = self.time_mlp(flow_t)
        instruction_vec = self._prepare_instruction(instruction=instruction)
        if instruction_vec is not None:
            if self.instruction_proj is None:
                raise RuntimeError("instruction_dim must be set when instruction is provided.")
            instruction_vec = instruction_vec.to(device=x.device, dtype=x.dtype)
            cond = time_cond + self.instruction_proj(instruction_vec)
        else:
            cond = time_cond

        for block, dino_feat in zip(self.blocks, dino_feats):
            dino_feat = dino_feat.to(device=x.device, dtype=x.dtype)
            if self.checkpoint_blocks and self.training:
                x = checkpoint(
                    lambda h, d, c: block(h, d, c),
                    x,
                    dino_feat,
                    cond,
                    use_reentrant=False,
                )
            else:
                x = block(x, dino_feat, cond)

        x = self.to_two_chans(x)
        return self.to_one_chan(x)
