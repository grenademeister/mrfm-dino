from contextlib import nullcontext
from pathlib import Path

import torch
from torch import Tensor

from model.listfm_backbone import LISTFMConfig, LISTFoundationModelBackbone
from model.listfm_backbone.module import VisionTextDecoder
from model.listfm_backbone.utils import logger, validate_tensor_channels, validate_tensor_dimensions, validate_tensors


class LISTFoundationModelDecoderPretrain(LISTFoundationModelBackbone):
    listfmconfig: LISTFMConfig
    vision_decoder: VisionTextDecoder

    def __init__(
        self,
        listfmconfig: LISTFMConfig,
        use_vision_decoder: bool,
        dino_model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        dino_lora_cfg: dict | None = None,
        dino_input_is_normalized: bool = True,
        qwen_model_path: str | None = None,
        qwen_lora_cfg: dict | None = None,
        qwen_dtype: str = "bf16",
    ) -> None:
        del qwen_model_path, qwen_lora_cfg, qwen_dtype
        super().__init__(
            listfmconfig=listfmconfig,
            use_vision_decoder=use_vision_decoder,
            dino_model_name=dino_model_name,
            dino_lora_cfg=dino_lora_cfg,
            dino_input_is_normalized=dino_input_is_normalized,
        )

        encoder_hidden_size = 768
        if hasattr(self.vision_encoder, "encoder") and hasattr(self.vision_encoder.encoder, "config"):
            encoder_hidden_size = int(getattr(self.vision_encoder.encoder.config, "hidden_size", encoder_hidden_size))

        if use_vision_decoder:
            self.vision_decoder = VisionTextDecoder(
                out_chans=1,
                encoder_feature_chans=listfmconfig.bottleneck_width,
                dino_feature_chans=encoder_hidden_size,
                feature_chans=listfmconfig.vision_enc_feat,
                decoder_feature_chans=listfmconfig.vision_dec_feat,
                num_pool_layers=listfmconfig.vision_enc_pool,
                image_width=listfmconfig.vision_img_w,
                instruction_dim=None,
                input_chans=listfmconfig.img_in_chan,
                latent_chans=listfmconfig.decoder_latent_channels,
                conditioned_blocks=listfmconfig.decoder_conditioned_blocks,
                checkpoint_blocks=listfmconfig.decoder_checkpoint_blocks,
            )

    def forward(
        self,
        img: Tensor,
        instruction_llm_ids: Tensor,
        instruction_llm_mask: Tensor | None = None,
        grad_encoder: bool = True,
        use_bottleneck: bool = True,
        flow_xt: Tensor | None = None,
        flow_t: Tensor | None = None,
    ) -> Tensor:
        del instruction_llm_ids, instruction_llm_mask
        del use_bottleneck
        validate_tensors([img])
        validate_tensor_dimensions([img], 4)
        validate_tensor_channels(img, self.listfmconfig.img_in_chan)

        if flow_xt is None or flow_t is None:
            raise ValueError("flow_xt and flow_t must be provided for rectified-flow decoding.")

        original_img = img
        img = self._preprocess_image(img=img)
        enc_ctx = nullcontext() if grad_encoder else torch.no_grad()
        with enc_ctx:
            _, dino_intermediates = self.vision_encoder(x=img, return_intermediates=True)
        expected_blocks = int(self.listfmconfig.decoder_conditioned_blocks)
        if len(dino_intermediates) < expected_blocks:
            raise RuntimeError(
                f"Expected at least {expected_blocks} DINO intermediate features, got {len(dino_intermediates)}."
            )
        dino_intermediates = dino_intermediates[-expected_blocks:]

        return self.vision_decoder(
            flow_xt=flow_xt,
            img=original_img,
            dino_intermediates=dino_intermediates,
            instruction=None,
            flow_t=flow_t,
        )


def load_from_ckpt(
    ckpt_path: Path,
    from_scratch: bool = False,
    use_vision_decoder: bool = True,
    use_vision_decoder_weights: bool = True,
    dino_model_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
    dino_lora_cfg: dict | None = None,
    dino_input_is_normalized: bool = True,
    qwen_model_path: str | None = None,
    qwen_lora_cfg: dict | None = None,
    qwen_dtype: str = "bf16",
    decoder_version: int = 2,
    decoder_latent_channels: int = 256,
    decoder_conditioned_blocks: int = 13,
    decoder_checkpoint_blocks: bool = True,
) -> LISTFoundationModelDecoderPretrain:
    if use_vision_decoder and not use_vision_decoder_weights:
        logger.warning(
            "use_vision_decoder_weights is False while use_vision_decoder is True. The vision decoder will be randomly initialized."
        )
    if not use_vision_decoder and use_vision_decoder_weights:
        raise ValueError("use_vision_decoder_weights cannot be True if use_vision_decoder is False")
    del qwen_model_path, qwen_lora_cfg, qwen_dtype

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path {ckpt_path} does not exist.")

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )
    if "model_state_dict" not in ckpt or "model_config" not in ckpt:
        raise KeyError("Invalid checkpoint format")

    listfmconfig = LISTFMConfig(**ckpt["model_config"])
    listfmconfig.text_enc_pretrained = None
    listfmconfig.decoder_version = decoder_version
    listfmconfig.decoder_latent_channels = decoder_latent_channels
    listfmconfig.decoder_conditioned_blocks = decoder_conditioned_blocks
    listfmconfig.decoder_checkpoint_blocks = decoder_checkpoint_blocks

    model = LISTFoundationModelDecoderPretrain(
        listfmconfig,
        use_vision_decoder=use_vision_decoder,
        dino_model_name=dino_model_name,
        dino_lora_cfg=dino_lora_cfg,
        dino_input_is_normalized=dino_input_is_normalized,
    )

    if from_scratch:
        logger.warning("Loading model from scratch. All weights are randomly initialized.")
        model.qc()
        return model

    model_state = model.state_dict()
    loaded_state = {}
    skipped = []
    decoder_ckpt_keys = 0
    loaded_decoder_keys = 0
    for key, value in ckpt["model_state_dict"].items():
        normalized_key = key[7:] if key.startswith("module.") else key
        module_name = normalized_key.split(".")[0]

        if module_name == "vision_decoder":
            decoder_ckpt_keys += 1
        if module_name not in {"vision_encoder", "bottleneck", "vision_decoder"}:
            continue
        if module_name == "vision_decoder" and not use_vision_decoder_weights:
            continue
        if normalized_key not in model_state:
            skipped.append(normalized_key)
            continue
        if model_state[normalized_key].shape != value.shape:
            skipped.append(normalized_key)
            continue
        loaded_state[normalized_key] = value
        if module_name == "vision_decoder":
            loaded_decoder_keys += 1

    if skipped:
        logger.warning(f"Skipped {len(skipped)} incompatible checkpoint keys. First skipped keys: {skipped[:5]}")
    if use_vision_decoder_weights and decoder_ckpt_keys > 0 and loaded_decoder_keys == 0:
        logger.warning(
            f"Detected incompatible legacy decoder weights in checkpoint. "
            f"Decoder v{listfmconfig.decoder_version} is randomly initialized."
        )

    model.load_state_dict(loaded_state, strict=False)
    model.qc()
    logger.success("Model state dict loaded successfully.")
    return model
