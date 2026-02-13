#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
from scipy.io import loadmat

try:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
except ImportError as exc:
    raise ImportError(
        "scikit-image is required. Install it in your active env, e.g. `pip install scikit-image`."
    ) from exc


def _to_image(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.squeeze(arr)

    if arr.ndim == 2:
        return arr

    if arr.ndim == 3:
        # Convert CHW to HWC when channel dimension is first.
        if arr.shape[0] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
            return np.moveaxis(arr, 0, -1)
        # Already HWC.
        if arr.shape[-1] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
            return arr
        # Fallback: average stacked planes.
        return arr.reshape(-1, arr.shape[-2], arr.shape[-1]).mean(axis=0)

    raise ValueError(f"Unsupported array shape for metric computation: {arr.shape}")


def _resolve_files(mat_dir: str | None, mat_glob: str | None) -> list[str]:
    if mat_glob:
        files = sorted(glob.glob(mat_glob))
        return [f for f in files if f.endswith(".mat")]

    if not mat_dir:
        raise ValueError("Provide either --mat-dir or --mat-glob")

    return sorted(str(p) for p in Path(mat_dir).rglob("*_res.mat"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSNR/SSIM from test .mat files")
    parser.add_argument("--mat-dir", type=str, default=None, help="Directory to search recursively for *_res.mat")
    parser.add_argument("--mat-glob", type=str, default=None, help="Glob pattern for .mat files")
    parser.add_argument("--pred-key", type=str, default="out", help="Prediction key in .mat")
    parser.add_argument("--target-key", type=str, default="label", help="Target key in .mat")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of files (0 = all)")
    args = parser.parse_args()

    files = _resolve_files(args.mat_dir, args.mat_glob)
    if args.limit > 0:
        files = files[: args.limit]

    if not files:
        raise FileNotFoundError("No .mat files found for the given input.")

    psnr_values: list[float] = []
    ssim_values: list[float] = []

    for mat_path in files:
        sample = loadmat(mat_path)
        if args.pred_key not in sample or args.target_key not in sample:
            raise KeyError(
                f"Missing key(s) in {mat_path}. Expected pred='{args.pred_key}', target='{args.target_key}'."
            )

        pred = _to_image(sample[args.pred_key])
        target = _to_image(sample[args.target_key])

        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch in {mat_path}: pred {pred.shape} vs target {target.shape}")

        data_range = float(np.max(target) - np.min(target))
        if data_range <= 0:
            data_range = 1.0

        channel_axis = -1 if pred.ndim == 3 else None

        psnr = peak_signal_noise_ratio(target, pred, data_range=data_range)
        ssim = structural_similarity(target, pred, data_range=data_range, channel_axis=channel_axis)

        psnr_values.append(float(psnr))
        ssim_values.append(float(ssim))

    psnr_arr = np.asarray(psnr_values, dtype=np.float64)
    ssim_arr = np.asarray(ssim_values, dtype=np.float64)

    print(f"files={len(files)}")
    print(
        "psnr_mean={:.6f} psnr_std={:.6f} psnr_min={:.6f} psnr_max={:.6f}".format(
            float(psnr_arr.mean()),
            float(psnr_arr.std(ddof=1)) if len(psnr_arr) > 1 else 0.0,
            float(psnr_arr.min()),
            float(psnr_arr.max()),
        )
    )
    print(
        "ssim_mean={:.6f} ssim_std={:.6f} ssim_min={:.6f} ssim_max={:.6f}".format(
            float(ssim_arr.mean()),
            float(ssim_arr.std(ddof=1)) if len(ssim_arr) > 1 else 0.0,
            float(ssim_arr.min()),
            float(ssim_arr.max()),
        )
    )


if __name__ == "__main__":
    main()
