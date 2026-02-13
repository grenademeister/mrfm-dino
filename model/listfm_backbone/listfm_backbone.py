"""
#  Copyright
#  Laboratory for Imaging Science and Technology
#  Seoul National University
#  email :
#
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from .module import BlockType, Bottleneck, VisionDecoder, VisionEncoder
from .utils import logger, validate_tensor_channels, validate_tensor_dimensions, validate_tensors


@dataclass
class LISTFMConfig:
    img_in_chan: int
    vision_enc_feat: int
    vision_enc_pool: int
    vision_enc_tf_layer: int
    vision_enc_tf_head: int
    vision_img_w: int
    vision_block_type: BlockType
    text_enc_context: int
    text_enc_vocab_size: int
    text_enc_tf_w: int
    text_enc_tf_layer: int
    text_enc_tf_head: int
    text_enc_pretrained: Path | None
    bottleneck_width: int
    bottleneck_layer: int
    bottleneck_head: int
    tokenizer_bpe: Path
    clip_emb_dim: int
    vision_dec_feat: int = 16
    decoder_version: int = 3
    decoder_latent_channels: int = 256

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, Path):
                d[k] = str(v)
        d.pop("_base_path", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "LISTFMConfig":
        d = dict(d)
        d.pop("_base_path", None)
        allowed_keys = set(cls.__dataclass_fields__.keys())
        d = {k: v for k, v in d.items() if k in allowed_keys}
        if "tokenizer_bpe" in d:
            d["tokenizer_bpe"] = Path(d["tokenizer_bpe"])
        if "text_enc_pretrained" in d and d["text_enc_pretrained"] is not None:
            d["text_enc_pretrained"] = Path(d["text_enc_pretrained"])
        return cls(**d)


class LISTFoundationModelBackbone(torch.nn.Module):
    listfmconfig: LISTFMConfig
    vision_encoder: VisionEncoder
    bottleneck: Bottleneck | None
    vision_decoder: VisionDecoder | None

    def __init__(
        self,
        listfmconfig: LISTFMConfig,
        use_vision_decoder: bool = False,
        use_bottleneck: bool = True,
        dino_model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        dino_lora_cfg: dict | None = None,
        dino_input_is_normalized: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(listfmconfig, LISTFMConfig):
            raise TypeError("listfmconfig must be an instance of LISTFMConfig")

        self._parameter_check(listfmconfig=listfmconfig)
        self.listfmconfig = listfmconfig
        self.listfmconfig.img_in_chan = 1

        dino_lora_cfg = {} if dino_lora_cfg is None else dino_lora_cfg
        self.vision_encoder = VisionEncoder(
            model_name=dino_model_name,
            input_size=None,
            input_is_normalized=dino_input_is_normalized,
            **dino_lora_cfg,
        )

        if use_bottleneck:
            context_length = max((listfmconfig.vision_img_w // 16) ** 2, 1024)
            self.bottleneck = Bottleneck(
                width=listfmconfig.bottleneck_width,
                layers=listfmconfig.bottleneck_layer,
                heads=listfmconfig.bottleneck_head,
                context_length=context_length,
            )
        else:
            self.bottleneck = None

        if use_vision_decoder:
            self.vision_decoder = VisionDecoder(
                out_chans=listfmconfig.img_in_chan,
                feature_chans=listfmconfig.vision_enc_feat,
                num_pool_layers=listfmconfig.vision_enc_pool,
                block_type=listfmconfig.vision_block_type,
            )
        else:
            self.vision_decoder = None

    def _parameter_check(
        self,
        listfmconfig: LISTFMConfig,
    ) -> None:
        vision_w = listfmconfig.vision_enc_feat * (2 ** (listfmconfig.vision_enc_pool - 1))
        if vision_w > listfmconfig.bottleneck_width:
            raise ValueError(f"Width check failed :{vision_w}, {listfmconfig.bottleneck_width}")

        if listfmconfig.bottleneck_width % listfmconfig.bottleneck_head != 0:
            raise ValueError("Bottleneck width must be divisible by bottleneck heads")

    @staticmethod
    def _pad_square(
        img: Tensor,
        target_size: int | None = None,
    ) -> Tensor:
        img_dims = img.dim()
        if img_dims not in {4, 3}:
            raise ValueError("Input image must be 3D or 4D tensor.")

        if img_dims == 3:
            img = img.unsqueeze(0)

        _, _, h, w = img.shape
        size = max(h, w)
        if target_size is not None:
            size = max(size, target_size)

        pad_h = (size - h) // 2
        pad_w = (size - w) // 2
        padding = (pad_w, size - w - pad_w, pad_h, size - h - pad_h)
        img = torch.nn.functional.pad(img, padding, mode="constant", value=0)

        if img_dims == 3:
            img = img.squeeze(0)

        return img

    def _resize_target_width(
        self,
        img: Tensor,
    ) -> Tensor:
        img_dims = img.dim()
        if img_dims not in {4, 3}:
            raise ValueError("Input image must be 3D or 4D tensor.")

        if img_dims == 3:
            img = img.unsqueeze(0)

        target_size = self.listfmconfig.vision_img_w
        _, _, h, w = img.shape
        if h == target_size and w == target_size:
            return img.squeeze(0) if img_dims == 3 else img

        if h > target_size or w > target_size:
            img = torch.nn.functional.interpolate(
                img,
                size=(target_size, target_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            img = self._pad_square(img, target_size=target_size)

        return img.squeeze(0) if img_dims == 3 else img

    def _preprocess_image(
        self,
        img: Tensor,
    ) -> Tensor:
        validate_tensors([img])
        validate_tensor_dimensions([img], 4)
        validate_tensor_channels(img, self.listfmconfig.img_in_chan)
        return self._resize_target_width(img=img)

    def encode_image(
        self,
        img: Tensor,
    ) -> Tensor:
        img = self._preprocess_image(img)
        img_full_feature = self.vision_encoder(x=img)
        validate_tensor_dimensions([img_full_feature], 4)
        return img_full_feature

    def fuse_modalities(
        self,
        img_feat: Tensor,
    ) -> Tensor:
        validate_tensors([img_feat])
        validate_tensor_dimensions([img_feat], 4)
        if self.bottleneck is None:
            raise RuntimeError("Bottleneck is disabled for this model instance.")

        b, h, w, c = img_feat.shape
        vision_tokens = img_feat.reshape(b, h * w, c)
        fused_vision, _ = self.bottleneck(vision_feature=vision_tokens, text_feature=None)
        return fused_vision.reshape(b, h, w, fused_vision.shape[-1])

    def inference(
        self,
        img: Tensor,
        use_backbone: bool = True,
    ) -> Tensor:
        validate_tensors([img])
        validate_tensor_dimensions([img], 4)
        validate_tensor_channels(img, self.listfmconfig.img_in_chan)

        img_full_feature = self.encode_image(img=img)
        if use_backbone:
            img_full_feature = self.fuse_modalities(img_feat=img_full_feature)

        return img_full_feature

    def qc(self) -> None:
        logger.debug("QC start.")
        img = torch.ones(
            2,
            self.listfmconfig.img_in_chan,
            self.listfmconfig.vision_img_w,
            self.listfmconfig.vision_img_w,
        )
        # Decoder expects raw vision-encoder final map, not bottleneck-fused features.
        img_full_feature = self.inference(img=img, use_backbone=False)
        logger.debug(f"img_full_feature size: {img_full_feature.shape}")

        if self.vision_decoder is not None and hasattr(self.vision_decoder, "dino_feature_chans") and img_full_feature.dim() == 4:
            recon_img = self.decode_image(
                img_feat=img_full_feature,
            )
            logger.debug(f"recon_img size: {recon_img.shape}")
            if recon_img.shape != img.shape:
                raise ValueError("Reconstructed image size does not match input image size.")

        logger.debug("QC success.")

    def decode_image(
        self,
        img_feat: torch.Tensor,
        flow_xt: torch.Tensor | None = None,
        flow_t: torch.Tensor | None = None,
        global_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del global_cond
        if self.vision_decoder is None:
            raise RuntimeError("Vision decoder not enabled.")
        if not hasattr(self.vision_decoder, "dino_feature_chans"):
            raise RuntimeError("decode_image in backbone is only supported for VisionTextDecoder.")
        if img_feat.dim() != 4:
            raise ValueError("VisionDecoder expects 4D (B, H, W, C) features.")
        if flow_xt is None:
            flow_xt = torch.randn(
                img_feat.shape[0],
                self.listfmconfig.img_in_chan,
                self.listfmconfig.vision_img_w,
                self.listfmconfig.vision_img_w,
                device=img_feat.device,
            )
        if flow_t is None:
            flow_t = torch.full((img_feat.shape[0], 1), 0.5, device=img_feat.device)
        return self.vision_decoder.forward(
            flow_xt=flow_xt,
            img=flow_xt,
            vision_last_hidden=img_feat,
            flow_t=flow_t,
            instruction_tokens=None,
            instruction_mask=None,
        )
