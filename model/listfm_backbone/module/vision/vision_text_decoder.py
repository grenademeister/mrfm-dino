import torch
from torch import nn
from torch.nn import functional as F


def _group_norm_count(chans: int) -> int:
    for group in (32, 16, 8, 4, 2, 1):
        if chans % group == 0:
            return group
    return 1


def _to_grayscale(x: torch.Tensor) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError("Expected 4D BCHW tensor.")
    if x.shape[1] == 1:
        return x
    if x.shape[1] >= 3:
        rgb = x[:, :3]
        # Fixed luminance projection keeps behavior deterministic for multi-channel inputs.
        return 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
    return torch.mean(x, dim=1, keepdim=True)


class LiteFiLMResBlock(nn.Module):
    def __init__(
        self,
        hidden_chans: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_group_norm_count(hidden_chans), hidden_chans)
        self.act = nn.SiLU(inplace=True)
        self.depthwise = nn.Conv2d(hidden_chans, hidden_chans, kernel_size=3, padding=1, groups=hidden_chans)
        self.pointwise = nn.Conv2d(hidden_chans, hidden_chans, kernel_size=1)
        self.film = nn.Linear(cond_dim, hidden_chans * 2)
        self.res_gate = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma.view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)

        h = self.norm(x)
        h = h * (1.0 + gamma) + beta
        h = self.depthwise(self.act(h))
        h = self.pointwise(self.act(h))
        return x + torch.tanh(self.res_gate) * h


class VisionTextDecoder(nn.Module):
    out_chans: int

    def __init__(
        self,
        out_chans: int = 1,
        dino_feature_chans: int = 768,
        feature_chans: int = 64,
        instruction_dim: int | None = None,
        latent_chans: int = 256,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()

        if out_chans != 1:
            raise ValueError(f"This decoder outputs fixed single-channel images; got out_chans={out_chans}.")

        hidden_chans = max(32, int(feature_chans), int(latent_chans // 4))
        cond_dim = hidden_chans

        self.out_chans = 1
        self.dino_feature_chans = int(dino_feature_chans)
        self.instruction_dim = instruction_dim

        self.vision_proj = nn.Conv2d(self.dino_feature_chans, hidden_chans, kernel_size=1)
        self.stem = nn.Conv2d(hidden_chans + 2, hidden_chans, kernel_size=3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

        self.instruction_proj = nn.Linear(instruction_dim, cond_dim, bias=False) if instruction_dim is not None else None
        self.instruction_pool = None
        if instruction_dim is not None:
            self.instruction_pool = nn.Sequential(
                nn.Linear(instruction_dim, instruction_dim),
                nn.SiLU(inplace=True),
                nn.Linear(instruction_dim, 1),
            )

        self.blocks = nn.ModuleList([LiteFiLMResBlock(hidden_chans=hidden_chans, cond_dim=cond_dim) for _ in range(num_blocks)])
        self.out_norm = nn.GroupNorm(_group_norm_count(hidden_chans), hidden_chans)
        self.out_head = nn.Conv2d(hidden_chans, 1, kernel_size=3, padding=1)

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

    def _prepare_vision(self, vision_last_hidden: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if vision_last_hidden.dim() != 4:
            raise ValueError("vision_last_hidden must be 4D with shape (B, H, W, C) or (B, C, H, W).")

        if vision_last_hidden.shape[-1] == self.dino_feature_chans:
            feat = vision_last_hidden.permute(0, 3, 1, 2).contiguous()
        elif vision_last_hidden.shape[1] == self.dino_feature_chans:
            feat = vision_last_hidden
        else:
            raise ValueError(
                f"vision_last_hidden channels mismatch: got {vision_last_hidden.shape}, expected {self.dino_feature_chans}."
            )

        feat = self.vision_proj(feat)
        if feat.shape[-2:] != target_hw:
            feat = F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)
        return feat

    def forward(
        self,
        flow_xt: torch.Tensor,
        img: torch.Tensor,
        vision_last_hidden: torch.Tensor,
        flow_t: torch.Tensor,
        instruction: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if flow_xt.dim() != 4 or img.dim() != 4:
            raise ValueError("flow_xt and img must be 4D tensors.")
        if flow_xt.shape[0] != img.shape[0]:
            raise ValueError("flow_xt and img must have the same batch size.")

        flow_gray = _to_grayscale(flow_xt)
        img_gray = _to_grayscale(img)

        if img_gray.shape[-2:] != flow_gray.shape[-2:]:
            img_gray = F.interpolate(img_gray, size=flow_gray.shape[-2:], mode="bilinear", align_corners=False)

        vision_feat = self._prepare_vision(vision_last_hidden=vision_last_hidden, target_hw=flow_gray.shape[-2:])
        x = self.stem(torch.cat([flow_gray, img_gray, vision_feat], dim=1))

        flow_t = self._prepare_flow_t(flow_t=flow_t, batch_size=x.shape[0]).to(device=x.device, dtype=x.dtype)
        cond = self.time_mlp(flow_t)

        instruction_vec = self._prepare_instruction(instruction=instruction)
        if instruction_vec is not None:
            if self.instruction_proj is None:
                raise RuntimeError("instruction_dim must be set when instruction is provided.")
            instruction_vec = instruction_vec.to(device=x.device, dtype=x.dtype)
            cond = cond + self.instruction_proj(instruction_vec)

        for block in self.blocks:
            x = block(x, cond)

        residual = self.out_head(F.silu(self.out_norm(x), inplace=True))
        return flow_gray + residual
