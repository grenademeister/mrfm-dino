import torch
from torch import nn

from ..transformer import LayerNorm, Transformer


class Bottleneck(nn.Module):
    def __init__(
        self,
        width: int,
        layers: int,
        heads: int,
        context_length: int,
    ) -> None:
        super().__init__()
        self.width = width
        self.layers = layers

        self.transformer = Transformer(
            width=width,
            layers=layers,
            heads=heads,
        )

        self.positional_embedding = nn.Parameter(torch.empty(context_length, width))
        self.ln_final = LayerNorm(width)

    def forward(
        self,
        vision_feature: torch.Tensor,
        text_feature: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        vision_feature = self._pad_feature_width(vision_feature)

        if text_feature is None:
            x = vision_feature
            x = x + self.positional_embedding[: x.shape[1]].type(torch.float32)
            x = self.transformer(x)
            x = self.ln_final(x).type(torch.float32)
            return x, None

        text_feature = self._pad_feature_width(text_feature)
        x = torch.cat((vision_feature, text_feature), dim=1)
        x = x + self.positional_embedding[: x.shape[1]].type(torch.float32)
        x = self.transformer(x)
        x = self.ln_final(x).type(torch.float32)
        vision_output = x[:, : vision_feature.shape[1], :]
        text_output = x[:, vision_feature.shape[1] :, :]
        return vision_output, text_output

    def _pad_feature_width(
        self,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        feature_chan = feature.shape[2]
        if feature_chan < self.width:
            pad = torch.zeros(
                size=(feature.shape[0], feature.shape[1], self.width - feature_chan),
                device=feature.device,
                dtype=feature.dtype,
            )
            return torch.cat((feature, pad), dim=2)
        return feature[:, :, : self.width]
