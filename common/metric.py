import numpy as np
import torch

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
except ImportError as exc:
    raise ImportError(
        "scikit-image is required for validation/test metrics. "
        "Install it in your active env (e.g. `pip install scikit-image`)."
    ) from exc

IMG_DIM: int = 4

def _apply_channel_and_mask(
    img: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if img.shape[1] == 2:
        img = torch.sqrt(img[:, :1, ...] ** 2 + img[:, 1:, ...] ** 2)
        ref = torch.sqrt(ref[:, :1, ...] ** 2 + ref[:, 1:, ...] ** 2)

    if mask is not None:
        if mask.shape[1] == 2:
            mask = torch.sqrt(mask[:, :1, ...] ** 2 + mask[:, 1:, ...] ** 2)
        img = img * mask
        ref = ref * mask

    return img, ref


def _sample_for_skimage(arr: np.ndarray) -> tuple[np.ndarray, int | None]:
    sample = arr.astype(np.float64, copy=False)
    if sample.shape[0] == 1:
        return sample[0], None
    return np.moveaxis(sample, 0, -1), -1


def _safe_data_range(ref: np.ndarray) -> float:
    data_range = float(ref.max() - ref.min())
    return data_range if data_range > 0.0 else 1.0


def calculate_ssim(
    img: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (img.dim() == IMG_DIM and ref.dim() == IMG_DIM):
        raise ValueError("All tensors must be 4D.")

    if mask is not None and mask.dim() != IMG_DIM:
        raise ValueError("Mask must be 4D.")

    img, ref = _apply_channel_and_mask(img, ref, mask)
    img_np = img.detach().cpu().numpy()
    ref_np = ref.detach().cpu().numpy()

    values: list[float] = []
    for i in range(ref_np.shape[0]):
        pred_i, channel_axis = _sample_for_skimage(img_np[i])
        ref_i, _ = _sample_for_skimage(ref_np[i])
        values.append(
            float(
                structural_similarity(
                    ref_i,
                    pred_i,
                    data_range=_safe_data_range(ref_i),
                    channel_axis=channel_axis,
                )
            )
        )

    return torch.tensor(values, dtype=torch.float32, device=img.device).view(-1, 1, 1, 1)


def calculate_psnr(
    img: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if not (img.dim() == IMG_DIM and ref.dim() == IMG_DIM):
        raise ValueError("All tensors must be 4D.")

    if mask is not None and mask.dim() != IMG_DIM:
        raise ValueError("Mask must be 4D.")

    img, ref = _apply_channel_and_mask(img, ref, mask)
    img_np = img.detach().cpu().numpy()
    ref_np = ref.detach().cpu().numpy()

    values: list[float] = []
    for i in range(ref_np.shape[0]):
        pred_i, _ = _sample_for_skimage(img_np[i])
        ref_i, _ = _sample_for_skimage(ref_np[i])
        values.append(
            float(
                peak_signal_noise_ratio(
                    ref_i,
                    pred_i,
                    data_range=_safe_data_range(ref_i),
                )
            )
        )

    return torch.tensor(values, dtype=torch.float32, device=img.device).view(-1, 1, 1, 1)
