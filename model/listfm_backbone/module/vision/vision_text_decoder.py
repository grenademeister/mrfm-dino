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
        max_tokens: int = 32,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.max_tokens = max_tokens

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(token_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(token_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def _truncate_tokens(
        self,
        instruction_tokens: torch.Tensor,
        instruction_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if instruction_tokens.dim() != 3:
            raise ValueError("instruction_tokens must be a 3D tensor of shape (B, N, D).")
        batch, seqlen, token_dim = instruction_tokens.shape
        if seqlen == 0:
            raise ValueError("instruction_tokens sequence length cannot be zero.")

        max_tokens = min(self.max_tokens, seqlen)
        selected_tokens = instruction_tokens.new_zeros((batch, max_tokens, token_dim))
        selected_mask = torch.zeros((batch, max_tokens), dtype=torch.bool, device=instruction_tokens.device)

        if instruction_mask is None:
            selected_tokens.copy_(instruction_tokens[:, :max_tokens])
            selected_mask.fill_(True)
            return selected_tokens, selected_mask

        if instruction_mask.dim() != 2 or instruction_mask.shape[:2] != (batch, seqlen):
            raise ValueError("instruction_mask must be a 2D tensor of shape (B, N) matching instruction_tokens.")

        mask_bool = instruction_mask.to(device=instruction_tokens.device, dtype=torch.bool)
        for idx in range(batch):
            valid_idx = torch.nonzero(mask_bool[idx], as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                continue
            valid_idx = valid_idx[:max_tokens]
            count = int(valid_idx.numel())
            selected_tokens[idx, :count] = instruction_tokens[idx, valid_idx]
            selected_mask[idx, :count] = True

        return selected_tokens, selected_mask

    def forward(
        self,
        x_map: torch.Tensor,
        instruction_tokens: torch.Tensor,
        instruction_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x_map.dim() != 4:
            raise ValueError("x_map must be a 4D BCHW tensor.")
        if x_map.shape[1] != self.hidden_dim:
            raise ValueError(f"x_map channels must be {self.hidden_dim}, got {x_map.shape[1]}.")

        tokens = instruction_tokens.to(device=x_map.device, dtype=x_map.dtype)
        selected_tokens, selected_mask = self._truncate_tokens(tokens, instruction_mask)
        if not bool(selected_mask.any().item()):
            return torch.zeros_like(x_map)

        no_valid = ~selected_mask.any(dim=1)
        if bool(no_valid.any().item()):
            selected_mask = selected_mask.clone()
            selected_tokens = selected_tokens.clone()
            selected_mask[no_valid, 0] = True
            selected_tokens[no_valid, 0] = 0.0

        batch, chans, height, width = x_map.shape
        x_tokens = x_map.flatten(2).transpose(1, 2)
        q = self.q_proj(x_tokens)
        k = self.k_proj(selected_tokens)
        v = self.v_proj(selected_tokens)

        q = q.view(batch, q.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, k.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, v.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

        attn_bias = torch.zeros((batch, 1, 1, k.shape[2]), dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(~selected_mask.view(batch, 1, 1, -1), float("-inf"))

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, x_tokens.shape[1], chans)
        attended = self.out_proj(attended)
        return attended.transpose(1, 2).reshape(batch, chans, height, width)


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
        self.vis_proj_256 = nn.Conv2d(self.dino_feature_chans, bottleneck_chans, kernel_size=1)

        self.time_mlp = nn.Sequential(
            nn.Linear(1, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
        )

        self.enc1 = FiLMResBlock(chans=base_chans, cond_dim=cond_dim)
        self.down1 = nn.Conv2d(base_chans, mid_chans, kernel_size=3, stride=2, padding=1)
        self.enc2 = FiLMResBlock(chans=mid_chans, cond_dim=cond_dim)
        self.down2 = nn.Conv2d(mid_chans, bottleneck_chans, kernel_size=3, stride=2, padding=1)

        self.mid1 = FiLMResBlock(chans=bottleneck_chans, cond_dim=cond_dim)
        self.mid2 = FiLMResBlock(chans=bottleneck_chans, cond_dim=cond_dim)
        self.text_cross_attn = (
            InstructionCrossAttention(
                hidden_dim=bottleneck_chans,
                token_dim=int(instruction_dim),
                num_heads=4,
                max_tokens=32,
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
            raise ValueError("vision_last_hidden must be 4D with shape (B, H, W, C) or (B, C, H, W).")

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
        return F.interpolate(source, size=target_hw, mode="bilinear", align_corners=False)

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
            raise ValueError(f"flow_xt and img must be single-channel tensors. Got {flow_xt.shape[1]} and {img.shape[1]}.")
        if flow_xt.shape[0] != img.shape[0]:
            raise ValueError("flow_xt and img must have the same batch size.")
        if flow_xt.shape[-2:] != img.shape[-2:]:
            raise ValueError("flow_xt and img must share the same spatial size.")

        vision_map = self._prepare_vision(vision_last_hidden=vision_last_hidden)
        vis_bias_64 = self.vis_proj_64(vision_map)
        vis_bias_128 = self.vis_proj_128(vision_map)
        vis_bias_256 = self.vis_proj_256(vision_map)

        x = self.stem(torch.cat([flow_xt, img], dim=1))

        flow_t = self._prepare_flow_t(flow_t=flow_t, batch_size=x.shape[0]).to(device=x.device, dtype=x.dtype)
        cond = self.time_mlp(flow_t)

        x = x + self._resize_like(vis_bias_64, x.shape[-2:])
        x = self.enc1(x, cond)
        skip1 = x

        x = self.down1(x)
        x = x + self._resize_like(vis_bias_128, x.shape[-2:])
        x = self.enc2(x, cond)
        skip2 = x

        x = self.down2(x)
        x = x + self._resize_like(vis_bias_256, x.shape[-2:])
        x = self.mid1(x, cond)
        x = self.mid2(x, cond)

        if instruction_tokens is not None:
            if self.text_cross_attn is None:
                raise RuntimeError("instruction_dim must be set when instruction_tokens are provided.")
            x = x + self.text_cross_attn(
                x_map=x,
                instruction_tokens=instruction_tokens,
                instruction_mask=instruction_mask,
            )

        x = F.interpolate(x, size=skip2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = self.fuse2(torch.cat([x, skip2], dim=1))
        x = x + self._resize_like(vis_bias_128, x.shape[-2:])
        x = self.dec2(x, cond)

        x = F.interpolate(x, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = self.fuse1(torch.cat([x, skip1], dim=1))
        x = x + self._resize_like(vis_bias_64, x.shape[-2:])
        x = self.dec1(x, cond)

        residual = self.out_head(F.silu(self.out_norm(x), inplace=True))
        return flow_xt + residual
