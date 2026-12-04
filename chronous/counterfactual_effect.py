"""Hybrid Counterfactual Intervention Effect Predictor: Frozen Y^(0) + Mechanistic Prior + Pluggable Residual."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

import numpy as np

from chronous.schemas import ACTIONS, PRED_LEN, QUANTILES, TARGETS


@dataclass(frozen=True)
class InterventionTransitionFeatures:
    """Scale-invariant state-transition vector for remediation actions."""

    # Control knobs (before & after)
    replicas_pre: float
    replicas_post: float
    cpu_limit_pre: float
    cpu_limit_post: float
    mem_limit_pre: float
    mem_limit_post: float
    rate_limit_ratio: float
    total_cpu_pre: float
    total_cpu_post: float
    total_mem_pre: float
    total_mem_post: float

    # Relative capacity ratios
    replica_ratio: float
    rel_replica_delta: float
    per_replica_cpu_ratio: float
    total_cpu_ratio: float
    mem_ratio: float

    # Saturation & DB-bottleneck indicators
    cpu_util_pre: float
    mem_mb_pre: float
    mem_util_pre: float
    latency_p50_ms_pre: float
    latency_p90_ms_pre: float
    rps_pre: float
    error_rate_pct_pre: float
    db_response_ms_pre: float
    db_latency_share_pre: float
    db_conn_pool_util_pre: float | None
    cpu_throttling_rate_pre: float | None
    queue_depth_pre: float | None

    # Action masks, scope & decay
    is_replica_scale: bool
    is_cpu_tune: bool
    is_mem_tune: bool
    is_load_shed: bool
    effect_scope: str
    time_since_action_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_intervention_transition_features(
    pre_state: dict[str, float | None],
    action: dict[str, float],
    *,
    time_since_action_s: float = 0.0,
) -> InterventionTransitionFeatures:
    """Build continuous, scale-invariant capacity-ratio and DB-bottleneck features."""
    rep_pre = max(float(pre_state.get("replicas", 1.0) or 1.0), 1e-6)
    cpu_pre = max(float(pre_state.get("cpu_limit", 0.5) or 0.5), 1e-6)
    mem_lim_pre = max(float(pre_state.get("mem_limit_mb", 256.0) or 256.0), 1e-6)

    rep_post = max(float(action.get("replicas", rep_pre)), 1e-6)
    cpu_post = max(float(action.get("cpu_limit", cpu_pre)), 1e-6)
    mem_lim_post = max(float(action.get("mem_limit_mb", mem_lim_pre)), 1e-6)
    rate_ratio = float(np.clip(float(action.get("rate_limit_ratio", 1.0)), 0.05, 2.0))

    tot_cpu_pre = rep_pre * cpu_pre
    tot_cpu_post = rep_post * cpu_post
    tot_mem_pre = rep_pre * mem_lim_pre
    tot_mem_post = rep_post * mem_lim_post

    cpu_util_pre = float(pre_state.get("cpu_quota_util_pct", 0.0) or 0.0)
    mem_mb_pre = float(pre_state.get("mem_mb", 0.0) or 0.0)
    lat_p50_pre = max(float(pre_state.get("latency_p50_ms", 0.0) or 0.0), 0.0)
    lat_p90_pre = max(float(pre_state.get("latency_p90_ms", lat_p50_pre) or lat_p50_pre), 0.0)
    rps_pre = max(float(pre_state.get("request_rate_rps", 0.0) or 0.0), 0.0)
    err_pre = float(pre_state.get("error_rate_pct", 0.0) or 0.0)
    db_ms_pre = max(float(pre_state.get("db_response_ms", 0.0) or 0.0), 0.0)

    db_share = float(np.clip(db_ms_pre / max(lat_p50_pre, 1e-6), 0.0, 1.0)) if lat_p50_pre > 0.0 else 0.0

    is_rep = abs(rep_post - rep_pre) > 1e-6
    is_cpu = abs(cpu_post - cpu_pre) > 1e-6
    is_mem = abs(mem_lim_post - mem_lim_pre) > 1e-6
    is_shed = abs(rate_ratio - 1.0) > 1e-6

    n_active = int(is_rep) + int(is_cpu) + int(is_mem) + int(is_shed)
    if n_active == 0:
        scope = "no_action"
    elif n_active > 1:
        scope = "combined_intervention"
    else:
        scope = "single_intervention"

    def _opt_float(k: str) -> float | None:
        v = pre_state.get(k)
        return None if v is None else float(v)

    return InterventionTransitionFeatures(
        replicas_pre=round(rep_pre, 4),
        replicas_post=round(rep_post, 4),
        cpu_limit_pre=round(cpu_pre, 4),
        cpu_limit_post=round(cpu_post, 4),
        mem_limit_pre=round(mem_lim_pre, 2),
        mem_limit_post=round(mem_lim_post, 2),
        rate_limit_ratio=round(rate_ratio, 4),
        total_cpu_pre=round(tot_cpu_pre, 4),
        total_cpu_post=round(tot_cpu_post, 4),
        total_mem_pre=round(tot_mem_pre, 2),
        total_mem_post=round(tot_mem_post, 2),
        replica_ratio=round(rep_post / rep_pre, 6),
        rel_replica_delta=round((rep_post - rep_pre) / rep_pre, 6),
        per_replica_cpu_ratio=round(cpu_post / cpu_pre, 6),
        total_cpu_ratio=round(tot_cpu_post / tot_cpu_pre, 6),
        mem_ratio=round(mem_lim_post / mem_lim_pre, 6),
        cpu_util_pre=round(cpu_util_pre, 4),
        mem_mb_pre=round(mem_mb_pre, 4),
        mem_util_pre=round(mem_mb_pre / mem_lim_pre, 6),
        latency_p50_ms_pre=round(lat_p50_pre, 4),
        latency_p90_ms_pre=round(lat_p90_pre, 4),
        rps_pre=round(rps_pre, 4),
        error_rate_pct_pre=round(err_pre, 4),
        db_response_ms_pre=round(db_ms_pre, 4),
        db_latency_share_pre=round(db_share, 6),
        db_conn_pool_util_pre=_opt_float("db_conn_pool_util_pre"),
        cpu_throttling_rate_pre=_opt_float("cpu_throttling_rate_pre"),
        queue_depth_pre=_opt_float("queue_depth_pre"),
        is_replica_scale=is_rep,
        is_cpu_tune=is_cpu,
        is_mem_tune=is_mem,
        is_load_shed=is_shed,
        effect_scope=scope,
        time_since_action_s=float(time_since_action_s),
    )


def compute_mechanistic_delta(
    features: InterventionTransitionFeatures,
    *,
    db_share_gate_threshold: float = 0.60,
    db_pool_saturation_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute analytical mechanistic delta Y_mech(X_t, A_t) with a DB-contention gate."""
    if features.effect_scope == "no_action":
        return {
            "delta": {
                "cpu_quota_util_pct": 0.0,
                "mem_mb": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p90_ms": 0.0,
                "error_rate_pct": 0.0,
                "request_rate_rps": 0.0,
            },
            "db_contention_gated": False,
            "worker_compute_share": round(1.0 - features.db_latency_share_pre, 6),
            "gate_reason": "no_action",
        }

    # 1. CPU utilization prior: scales inversely with aggregate CPU capacity, proportionally with load
    eff_cpu_post = float(
        np.clip(
            features.cpu_util_pre * (features.rate_limit_ratio / max(features.total_cpu_ratio, 1e-6)),
            0.0,
            100.0,
        )
    )
    delta_cpu = eff_cpu_post - features.cpu_util_pre

    # 2. DB-contention gate: prevents hallucinating linear latency speedup when DB dominates
    db_pool_sat = features.db_conn_pool_util_pre if features.db_conn_pool_util_pre is not None else 0.0
    db_dominated = features.db_latency_share_pre >= db_share_gate_threshold
    pool_saturated = db_pool_sat >= db_pool_saturation_threshold
    db_gated = bool(
        (db_dominated or pool_saturated)
        and (features.is_replica_scale or features.is_cpu_tune)
        and not features.is_load_shed
    )

    worker_share = max(0.0, 1.0 - features.db_latency_share_pre)
    # Only the worker-compute portion of latency responds to CPU/replica relief
    # Under DB contention, replica scaling cannot reduce DB latency and is attenuated by gate factor
    relief_factor = max(features.total_cpu_ratio, 1e-6) / max(features.rate_limit_ratio, 1e-6)
    if relief_factor >= 1.0:
        # Capacity increase or load shedding: worker compute portion speeds up; DB portion stays fixed
        # (unless load shedding also reduces arrival pressure on DB)
        worker_scale = 1.0 / relief_factor
        db_scale = features.rate_limit_ratio if features.is_load_shed else 1.0
        if db_gated and features.is_replica_scale and not features.is_cpu_tune:
            # Pure replica scale-up under DB bottleneck: attenuate worker speedup heavily
            worker_scale = 1.0 - 0.15 * (1.0 - worker_scale)
    else:
        # Capacity reduction slows worker compute portion
        worker_scale = 1.0 / relief_factor
        db_scale = 1.0

    combined_lat_mult = worker_share * worker_scale + features.db_latency_share_pre * db_scale
    delta_p50 = features.latency_p50_ms_pre * (combined_lat_mult - 1.0)
    delta_p90 = features.latency_p90_ms_pre * (combined_lat_mult - 1.0)

    # 3. Memory footprint prior (aggregate container RSS increases when adding replicas)
    delta_mem = 0.0
    if features.is_replica_scale:
        delta_mem = (features.replicas_post - features.replicas_pre) * 18.0

    # 4. Throughput prior
    if features.is_load_shed:
        delta_rps = features.rps_pre * (features.rate_limit_ratio - 1.0)
    elif features.total_cpu_ratio > 1.0 and features.cpu_util_pre >= 60.0 and not db_gated:
        # Modest throughput recovery when CPU saturation is relieved
        delta_rps = features.rps_pre * min(0.15, 0.05 * (features.total_cpu_ratio - 1.0))
    else:
        delta_rps = 0.0

    gate_reason = (
        "db_pool_or_latency_share_saturated"
        if db_gated
        else ("db_share_attenuated_worker_only" if features.db_latency_share_pre > 0.0 else "cpu_bound")
    )
    return {
        "delta": {
            "cpu_quota_util_pct": round(float(delta_cpu), 4),
            "mem_mb": round(float(delta_mem), 4),
            "latency_p50_ms": round(float(delta_p50), 4),
            "latency_p90_ms": round(float(delta_p90), 4),
            "error_rate_pct": 0.0,
            "request_rate_rps": round(float(delta_rps), 4),
        },
        "db_contention_gated": db_gated,
        "worker_compute_share": round(float(worker_share), 6),
        "gate_reason": gate_reason,
    }


class ResidualEffectModel(Protocol):
    """Pluggable interface for learned residual treatment-effect models tau_hat(X_t, A_t, G)."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        """Return predicted residual deltas keyed by metric name."""
        ...


class ZeroResidualEffectModel:
    """Fail-closed default residual model used whenever training_eligible=False."""

    def predict_residual(self, features: InterventionTransitionFeatures) -> dict[str, float]:
        return {
            "cpu_quota_util_pct": 0.0,
            "mem_mb": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p90_ms": 0.0,
            "error_rate_pct": 0.0,
            "request_rate_rps": 0.0,
        }


def predict_frozen_chronos_no_action_baseline(
    pipe: Any,
    target_history: np.ndarray,
    past_covariates: dict[str, np.ndarray],
    *,
    prediction_length: int = PRED_LEN,
    quantiles: Sequence[float] = QUANTILES,
) -> np.ndarray:
    """Run frozen Chronos-2 with constant no-action future covariates to produce Y^(0)."""
    ctrl_future = {
        k: np.full(prediction_length, float(past_covariates[k][-1]) if k in past_covariates else 0.0, dtype="float32")
        for k in ACTIONS
    }
    inp = {
        "target": np.asarray(target_history, dtype="float32"),
        "past_covariates": {k: np.asarray(past_covariates[k], dtype="float32") for k in ACTIONS if k in past_covariates},
        "future_covariates": ctrl_future,
    }
    pred = pipe.predict([inp], prediction_length=prediction_length)[0]
    arr = pred.float().cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred, dtype=float)
    q_list = list(quantiles)
    med_idx = q_list.index(0.5) if 0.5 in q_list else len(q_list) // 2
    return arr[:, med_idx, :]


class CloudLSTMObservationalProvider:
    """Optional Y^(0) observational baseline provider backed by CausalTwin-CloudLSTM-Attention."""

    def __init__(self, checkpoint_dir: str | None = None, *, device: str = "cpu") -> None:
        from causaltwin.cloudlstm.train import load_cloudlstm_checkpoint

        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir is required for CloudLSTMObservationalProvider.")
        self.model, self.scaler, self.metadata = load_cloudlstm_checkpoint(checkpoint_dir, device=device)
        self.device = device

    def predict_y0(
        self,
        context_window: np.ndarray,
        *,
        context_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
        pre_state: dict[str, float | None] | None = None,
    ) -> dict[str, float]:
        from causaltwin.cloudlstm.evaluate import predict_cloudlstm_windows

        cfg = self.model.config
        if prediction_length != cfg.prediction_horizon:
            raise ValueError(
                f"Horizon mismatch: requested {prediction_length}, CloudLSTM configured for {cfg.prediction_horizon}."
            )
        arr = np.asarray(context_window, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        if arr.ndim != 3 or arr.shape[1] != cfg.context_length or arr.shape[2] != cfg.input_dim:
            raise ValueError(
                f"Incompatible context shape {tuple(arr.shape)}; expected (B, {cfg.context_length}, {cfg.input_dim})."
            )
        mask = (
            np.asarray(context_mask, dtype=np.float32)
            if context_mask is not None
            else np.isfinite(arr).astype(np.float32)
        )
        if mask.ndim == 2:
            mask = mask[np.newaxis, :, :]

        use_revin = bool(self.metadata.get("training_config", {}).get("use_revin", False))
        preds, _ = predict_cloudlstm_windows(self.model, self.scaler, arr, mask, device=self.device, use_revin=use_revin)
        means = {feat: float(np.mean(preds[0, :, i])) for i, feat in enumerate(cfg.target_features)}
        ps = pre_state or {}
        return {
            "cpu_quota_util_pct": means.get("cpu", float(ps.get("cpu_quota_util_pct") or 0.0)),
            "mem_mb": means.get("mem", float(ps.get("mem_mb") or 0.0)),
            "latency_p50_ms": means.get("latency_p50", float(ps.get("latency_p50_ms") or 0.0)),
            "latency_p90_ms": means.get("latency_p90", float(ps.get("latency_p90_ms") or 0.0)),
            "error_rate_pct": means.get("error_rate", float(ps.get("error_rate_pct") or 0.0)),
            "request_rate_rps": means.get("rps", float(ps.get("request_rate_rps") or 0.0)),
        }


class HybridCounterfactualPredictor:
    """Predict post-intervention outcomes: Y^(1) = Y^(0) + Delta_Y_mech + tau_residual."""

    def __init__(
        self,
        *,
        chronos_pipe: Any | None = None,
        cloudlstm_provider: CloudLSTMObservationalProvider | None = None,
        y0_provider: str = "chronos2",
        residual_model: ResidualEffectModel | None = None,
        training_eligible: bool = False,
    ) -> None:
        if y0_provider not in {"chronos2", "cloudlstm"}:
            raise ValueError(f"Unsupported y0_provider '{y0_provider}'; expected 'chronos2' or 'cloudlstm'.")
        self.y0_provider = y0_provider
        self.chronos_pipe = chronos_pipe
        self.cloudlstm_provider = cloudlstm_provider
        self.training_eligible = bool(training_eligible)
        # Fail-closed: force zero residual model whenever training_eligible is False
        self.residual_model: ResidualEffectModel = (
            residual_model if (self.training_eligible and residual_model is not None) else ZeroResidualEffectModel()
        )
        self.residual_active = bool(self.training_eligible and residual_model is not None)

    def predict_counterfactual(
        self,
        *,
        pre_state: dict[str, float | None],
        action: dict[str, float],
        y0_baseline: dict[str, float] | None = None,
        target_history: np.ndarray | None = None,
        past_covariates: dict[str, np.ndarray] | None = None,
        cloudlstm_context: np.ndarray | None = None,
        cloudlstm_mask: np.ndarray | None = None,
        prediction_length: int = PRED_LEN,
    ) -> dict[str, Any]:
        """Compute Y^(1) = Y^(0) + Delta_Y_mech + tau_residual."""
        features = build_intervention_transition_features(pre_state, action)
        mech = compute_mechanistic_delta(features)
        tau_res = self.residual_model.predict_residual(features)

        if y0_baseline is None:
            if self.y0_provider == "cloudlstm":
                if self.cloudlstm_provider is None or cloudlstm_context is None:
                    raise ValueError("y0_provider='cloudlstm' requires cloudlstm_provider and cloudlstm_context.")
                y0_baseline = self.cloudlstm_provider.predict_y0(
                    cloudlstm_context,
                    context_mask=cloudlstm_mask,
                    prediction_length=prediction_length,
                    pre_state=pre_state,
                )
            elif self.chronos_pipe is not None and target_history is not None and past_covariates is not None:
                y0_arr = predict_frozen_chronos_no_action_baseline(
                    self.chronos_pipe, target_history, past_covariates, prediction_length=prediction_length
                )
                y0_means = {t: float(np.mean(y0_arr[i])) for i, t in enumerate(TARGETS)}
                y0_baseline = {
                    "cpu_quota_util_pct": y0_means["cpu"],
                    "mem_mb": y0_means["mem"],
                    "latency_p50_ms": float(pre_state.get("latency_p50_ms", y0_means["latency_p95"]) or y0_means["latency_p95"]),
                    "latency_p90_ms": y0_means["latency_p95"],
                    "error_rate_pct": y0_means["error_rate"],
                    "request_rate_rps": y0_means["rps"],
                }
            else:
                # Fallback to last observed pre-intervention state (persistence Y^(0))
                y0_baseline = {
                    "cpu_quota_util_pct": features.cpu_util_pre,
                    "mem_mb": features.mem_mb_pre,
                    "latency_p50_ms": features.latency_p50_ms_pre,
                    "latency_p90_ms": features.latency_p90_ms_pre,
                    "error_rate_pct": features.error_rate_pct_pre,
                    "request_rate_rps": features.rps_pre,
                }

        y1_pred = {
            k: round(float(y0_baseline.get(k, 0.0)) + float(mech["delta"].get(k, 0.0)) + float(tau_res.get(k, 0.0)), 4)
            for k in ("cpu_quota_util_pct", "mem_mb", "latency_p50_ms", "latency_p90_ms", "error_rate_pct", "request_rate_rps")
        }
        return {
            "effect_scope": features.effect_scope,
            "residual_active": self.residual_active,
            "db_contention_gated": mech["db_contention_gated"],
            "gate_reason": mech["gate_reason"],
            "worker_compute_share": mech["worker_compute_share"],
            "features": features.to_dict(),
            "y0_baseline": y0_baseline,
            "delta_mech": mech["delta"],
            "tau_residual": tau_res,
            "y1_predicted": y1_pred,
        }
