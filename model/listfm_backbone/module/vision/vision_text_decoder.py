import torch
from torch import nn
from torch.nn import functional as F


def _group_norm_count(chans: int) -> int:
    for group in (32, 16, 8, 4, 2, 1):
        if chans % group == 0:
            return group
    return 1


class FiLMResBlock(nn.Module):
    def __init__(
        self,
        chans: int,
        cond_dim: int,
    ) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_group_norm_count(chans), chans)
        self.act = nn.SiLU(inplace=True)
        self.depthwise = nn.Conv2d(chans, chans, kernel_size=3, padding=1, groups=chans)
        self.pointwise = nn.Conv2d(chans, chans, kernel_size=1)
        self.film = nn.Linear(cond_dim, chans * 2)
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


class InstructionCrossAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        token_dim: int,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.norm_x = nn.LayerNorm(hidden_dim)
        self.norm_inst = nn.LayerNorm(token_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(token_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(token_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(
        self,
        x_map: torch.Tensor,
        instruction_tokens: torch.Tensor,
        instruction_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_map.dim() != 4:
            raise ValueError("x_map must be a 4D BCHW tensor.")
        if x_map.shape[1] != self.hidden_dim:
            raise ValueError(
                f"x_map channels must be {self.hidden_dim}, got {x_map.shape[1]}."
            )

        if instruction_tokens.dim() != 3:
            raise ValueError(
                "instruction_tokens must be a 3D tensor of shape (B, N, D)."
            )

        tokens = instruction_tokens.to(device=x_map.device, dtype=x_map.dtype)
        tokens = self.norm_inst(tokens)

        selected_mask: torch.Tensor | None = None
        if instruction_mask is not None:
            if (
                instruction_mask.dim() != 2
                or instruction_mask.shape[:2] != tokens.shape[:2]
            ):
                raise ValueError(
                    "instruction_mask must be a 2D tensor of shape (B, N) matching instruction_tokens."
                )
            selected_mask = instruction_mask.to(device=tokens.device, dtype=torch.bool)
            if not bool(selected_mask.any().item()):
                return x_map
            tokens = tokens * selected_mask.unsqueeze(-1).to(tokens.dtype)

        batch, chans, height, width = x_map.shape
        x_tokens = x_map.flatten(2).transpose(1, 2)
        x_tokens = self.norm_x(x_tokens)
        q = self.q_proj(x_tokens)
        k = self.k_proj(tokens)
        v = self.v_proj(tokens)

        q = q.view(batch, q.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, k.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, v.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        attn_bias = None
        if selected_mask is not None:
            attn_bias = torch.zeros(
                (batch, 1, 1, k.shape[2]), dtype=q.dtype, device=q.device
            )
            attn_bias = attn_bias.masked_fill(
                ~selected_mask.view(batch, 1, 1, -1), float("-inf")
            )

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
        )
        attended = (
            attended.transpose(1, 2).contiguous().view(batch, x_tokens.shape[1], chans)
        )
        attended = self.out_proj(attended)
        return x_map + attended.transpose(1, 2).reshape(batch, chans, height, width)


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
            raise ValueError(
                f"This decoder outputs fixed single-channel images; got out_chans={out_chans}."
            )

        del feature_chans, latent_chans, num_blocks

        base_chans = 64
        mid_chans = 128
        bottleneck_chans = 256
        cond_dim = bottleneck_chans

        self.out_chans = 1
        self.dino_feature_chans = int(dino_feature_chans)
        self.instruction_dim = instruction_dim

        self.stem = nn.Conv2d(2, base_chans, kernel_size=3, padding=1)
        self.vis_proj_64 = nn.Conv2d(self.dino_feature_chans, base_chans, kernel_size=1)
        self.vis_proj_128 = nn.Conv2d(self.dino_feature_chans, mid_chans, kernel_size=1)
        self.vis_proj_256 = nn.Conv2d(
            self.dino_feature_chans, bottleneck_chans, kernel_size=1
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

        self.enc1 = FiLMResBlock(chans=base_chans, cond_dim=cond_dim)
        self.down1 = nn.Conv2d(
            base_chans, mid_chans, kernel_size=3, stride=2, padding=1
        )
        self.enc2 = FiLMResBlock(chans=mid_chans, cond_dim=cond_dim)
        self.down2 = nn.Conv2d(
            mid_chans, bottleneck_chans, kernel_size=3, stride=2, padding=1
        )

        self.mid1 = FiLMResBlock(chans=bottleneck_chans, cond_dim=cond_dim)
        self.mid2 = FiLMResBlock(chans=bottleneck_chans, cond_dim=cond_dim)
        self.inst_attn_enc1 = (
            InstructionCrossAttention(
                hidden_dim=base_chans, token_dim=int(instruction_dim), num_heads=4
            )
            if instruction_dim is not None
            else None
        )
        self.inst_attn_enc2 = (
            InstructionCrossAttention(
                hidden_dim=mid_chans, token_dim=int(instruction_dim), num_heads=4
            )
            if instruction_dim is not None
            else None
        )
        self.inst_attn_mid = (
            InstructionCrossAttention(
                hidden_dim=bottleneck_chans, token_dim=int(instruction_dim), num_heads=4
            )
            if instruction_dim is not None
            else None
        )

        self.up2 = nn.Conv2d(bottleneck_chans, mid_chans, kernel_size=3, padding=1)
        self.fuse2 = nn.Conv2d(mid_chans + mid_chans, mid_chans, kernel_size=1)
        self.dec2 = FiLMResBlock(chans=mid_chans, cond_dim=cond_dim)

        self.up1 = nn.Conv2d(mid_chans, base_chans, kernel_size=3, padding=1)
        self.fuse1 = nn.Conv2d(base_chans + base_chans, base_chans, kernel_size=1)
        self.dec1 = FiLMResBlock(chans=base_chans, cond_dim=cond_dim)
        self.inst_attn_dec2 = (
            InstructionCrossAttention(
                hidden_dim=mid_chans, token_dim=int(instruction_dim), num_heads=4
            )
            if instruction_dim is not None
            else None
        )
        self.inst_attn_dec1 = (
            InstructionCrossAttention(
                hidden_dim=base_chans, token_dim=int(instruction_dim), num_heads=4
            )
            if instruction_dim is not None
            else None
        )

        self.out_norm = nn.GroupNorm(_group_norm_count(base_chans), base_chans)
        self.out_head = nn.Conv2d(base_chans, 1, kernel_size=3, padding=1)

    def _prepare_flow_t(self, flow_t: torch.Tensor, batch_size: int) -> torch.Tensor:
        if flow_t.dim() == 1:
            flow_t = flow_t.view(batch_size, 1)
        if flow_t.dim() == 4:
            flow_t = flow_t.view(batch_size, -1)
        if flow_t.dim() != 2 or flow_t.shape[1] != 1:
            raise ValueError("flow_t must be a (B, 1) or (B, 1, 1, 1) tensor.")
        return flow_t

    def _prepare_vision(self, vision_last_hidden: torch.Tensor) -> torch.Tensor:
        if vision_last_hidden.dim() != 4:
            raise ValueError(
                "vision_last_hidden must be 4D with shape (B, H, W, C) or (B, C, H, W)."
            )

        if vision_last_hidden.shape[-1] == self.dino_feature_chans:
            feat = vision_last_hidden.permute(0, 3, 1, 2).contiguous()
        elif vision_last_hidden.shape[1] == self.dino_feature_chans:
            feat = vision_last_hidden
        else:
            raise ValueError(
                f"vision_last_hidden channels mismatch: got {vision_last_hidden.shape}, expected {self.dino_feature_chans}."
            )

        return feat

    @staticmethod
    def _resize_like(source: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        if source.shape[-2:] == target_hw:
            return source
        return F.interpolate(
            source, size=target_hw, mode="bilinear", align_corners=False
        )

    def forward(
        self,
        flow_xt: torch.Tensor,
        img: torch.Tensor,
        vision_last_hidden: torch.Tensor,
        flow_t: torch.Tensor,
        instruction_tokens: torch.Tensor | None = None,
        instruction_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if flow_xt.dim() != 4 or img.dim() != 4:
            raise ValueError("flow_xt and img must be 4D tensors.")
        if flow_xt.shape[1] != 1 or img.shape[1] != 1:
            raise ValueError(
                f"flow_xt and img must be single-channel tensors. Got {flow_xt.shape[1]} and {img.shape[1]}."
            )
        if flow_xt.shape[0] != img.shape[0]:
            raise ValueError("flow_xt and img must have the same batch size.")
        if flow_xt.shape[-2:] != img.shape[-2:]:
            raise ValueError("flow_xt and img must share the same spatial size.")

        vision_map = self._prepare_vision(vision_last_hidden=vision_last_hidden)
        vis_bias_64 = self.vis_proj_64(vision_map)
        vis_bias_128 = self.vis_proj_128(vision_map)
        vis_bias_256 = self.vis_proj_256(vision_map)

        x = self.stem(torch.cat([flow_xt, img], dim=1))

        flow_t = self._prepare_flow_t(flow_t=flow_t, batch_size=x.shape[0]).to(
            device=x.device, dtype=x.dtype
        )
        cond = self.time_mlp(flow_t)

        x = x + self._resize_like(vis_bias_64, x.shape[-2:])
        x = self.enc1(x, cond)
        if instruction_tokens is not None:
            if self.inst_attn_enc1 is None:
                raise RuntimeError(
                    "instruction_dim must be set when instruction_tokens are provided."
                )
            x = self.inst_attn_enc1(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )
        skip1 = x

        x = self.down1(x)
        x = x + self._resize_like(vis_bias_128, x.shape[-2:])
        x = self.enc2(x, cond)
        if instruction_tokens is not None:
            if self.inst_attn_enc2 is None:
                raise RuntimeError(
                    "instruction_dim must be set when instruction_tokens are provided."
                )
            x = self.inst_attn_enc2(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )
        skip2 = x

        x = self.down2(x)
        x = x + self._resize_like(vis_bias_256, x.shape[-2:])
        x = self.mid1(x, cond)
        x = self.mid2(x, cond)

        if instruction_tokens is not None:
            if self.inst_attn_mid is None:
                raise RuntimeError(
                    "instruction_dim must be set when instruction_tokens are provided."
                )
            x = self.inst_attn_mid(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )

        x = F.interpolate(
            x, size=skip2.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.up2(x)
        x = self.fuse2(torch.cat([x, skip2], dim=1))
        x = x + self._resize_like(vis_bias_128, x.shape[-2:])
        x = self.dec2(x, cond)
        if instruction_tokens is not None:
            if self.inst_attn_dec2 is None:
                raise RuntimeError(
                    "instruction_dim must be set when instruction_tokens are provided."
                )
            x = self.inst_attn_dec2(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )

        x = F.interpolate(
            x, size=skip1.shape[-2:], mode="bilinear", align_corners=False
        )
        x = self.up1(x)
        x = self.fuse1(torch.cat([x, skip1], dim=1))
        x = x + self._resize_like(vis_bias_64, x.shape[-2:])
        x = self.dec1(x, cond)
        if instruction_tokens is not None:
            if self.inst_attn_dec1 is None:
                raise RuntimeError(
                    "instruction_dim must be set when instruction_tokens are provided."
                )
            x = self.inst_attn_dec1(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )

        residual = self.out_head(F.silu(self.out_norm(x), inplace=True))
        return residual
