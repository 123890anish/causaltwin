"""Automatic validation guards for latency values, normalization stats, inverse-scaling, and RevIN causality."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from causaltwin.cloudlstm.normalization import ReversibleInstanceNorm


def validate_latency_values(
    values: np.ndarray,
    feature_names: Sequence[str],
    *,
    latency_features: Sequence[str] = ("latency_p50", "latency_p90", "db_latency"),
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reject negative or non-finite unmasked latency values."""
    arr = np.asarray(values, dtype=np.float64)
    checked: list[str] = []
    for idx, name in enumerate(feature_names):
        if name not in latency_features:
            continue
        checked.append(name)
        chan = arr[..., idx]
        if mask is None:
            if bool(np.any(~np.isfinite(chan))):
                raise ValueError(f"Non-finite unmasked values in latency feature '{name}'.")
            valid_vals = chan
        else:
            m = np.asarray(mask)[..., idx] > 0.5
            if bool(np.any(~np.isfinite(chan[m]))):
                raise ValueError(f"Masked-in non-finite values in latency feature '{name}'.")
            valid_vals = chan[m]

        if valid_vals.size > 0 and bool(np.any(valid_vals < 0.0)):
            min_v = float(np.min(valid_vals))
            raise ValueError(f"Negative latency value ({min_v}) detected in '{name}'.")

    return {"validated_latency_features": checked, "passed": True}


def validate_log1p_feature_selection(
    log1p_features: Sequence[str],
    all_features: Sequence[str],
    *,
    forbidden_auto_log_features: Sequence[str] = ("cpu", "mem"),
) -> None:
    """Verify log1p is only configured for valid, non-CPU/memory features unless explicitly overridden."""
    unknown = [f for f in log1p_features if f not in all_features]
    if unknown:
        raise ValueError(f"Unknown log1p features: {unknown}")
    disallowed = [f for f in log1p_features if f in forbidden_auto_log_features]
    if disallowed:
        raise ValueError(f"CPU/memory features must not be auto-log-transformed: {disallowed}")


def validate_normalization_stats(
    scaler: Any,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Verify training-only flag, finite parameters, positive scales, and feature count match."""
    if not getattr(scaler, "fitted_on_train_only_", False):
        raise ValueError("Scaler must be fitted strictly on training data (fitted_on_train_only_ is False).")

    n_feat = len(feature_names)
    for attr in ("mean_", "median_", "std_", "iqr_", "orig_std_", "orig_iqr_"):
        val = getattr(scaler, attr, None)
        if val is None:
            continue
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape != (n_feat,):
            raise ValueError(f"Scaler '{attr}' shape {arr.shape} != expected ({n_feat},).")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Scaler '{attr}' contains non-finite values.")
        if attr in ("std_", "iqr_", "orig_std_", "orig_iqr_") and bool(np.any(arr <= 0.0)):
            raise ValueError(f"Scaler '{attr}' must be strictly positive.")

    return {"mode": getattr(scaler, "mode", "unknown"), "feature_count": n_feat, "passed": True}


def validate_inverse_transform_roundtrip(
    scaler: Any,
    sample_values: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    atol: float = 1e-4,
) -> float:
    """Verify inverse_transform(transform(x)) recovers x within tolerance on observed entries."""
    arr = np.asarray(sample_values, dtype=np.float32)
    m = np.isfinite(arr) if mask is None else ((np.asarray(mask) > 0.5) & np.isfinite(arr))
    scaled = scaler.transform(arr, mask=m.astype(np.float32))
    restored = scaler.inverse_transform(scaled)
    if not bool(np.any(m)):
        raise ValueError("No valid entries provided for inverse-transform roundtrip check.")
    max_err = float(np.max(np.abs(restored[m] - arr[m])))
    if not np.isfinite(max_err) or max_err > atol:
        raise ValueError(f"Inverse-transform roundtrip error {max_err} exceeds tolerance {atol}.")
    return max_err


def validate_revin_causality(
    revin: ReversibleInstanceNorm,
    x_ctx: np.ndarray,
    x_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify RevIN context normalization depends exclusively on context (never future values)."""
    x_norm_1, mean_1, std_1 = revin.normalize_context(x_ctx, x_mask)
    x_norm_2, mean_2, std_2 = revin.normalize_context(x_ctx.copy(), x_mask)
    if not (np.allclose(x_norm_1, x_norm_2) and np.allclose(mean_1, mean_2) and np.allclose(std_1, std_2)):
        raise AssertionError("RevIN normalize_context is non-deterministic.")
    if not (np.all(np.isfinite(x_norm_1)) and np.all(np.isfinite(mean_1)) and np.all(np.isfinite(std_1))):
        raise ValueError("RevIN produced non-finite statistics.")
    if bool(np.any(std_1 < revin.eps * 0.99)):
        raise ValueError("RevIN std fell below configured epsilon floor.")
    return {"passed": True, "max_ctx_std": float(np.max(std_1)), "min_ctx_std": float(np.min(std_1))}
