"""Public entry point for scoring candidate interventions (feasibility handled by optimization/)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from NNR.candidates import generate_candidates
from NNR.features import extract_features
from NNR.model import FeatureSchemaError
from NNR.safety import NO_VALID_RECOMMENDATION
from NNR.schema import FEATURE_NAMES, METRICS, TrajectoryBundle


def rank_interventions(
    service: str,
    state: dict[str, Any],
    history: np.ndarray,
    past_actions: dict[str, np.ndarray],
    limits: dict[str, float],
    ctx: dict[str, Any],
    forecast_fn: Callable[[np.ndarray, dict[str, np.ndarray], dict[str, dict[str, float]]], dict[str, np.ndarray]],
    model: torch.nn.Module,
    target_service: str | None = None,
    feasibility_fn: Callable[[list[Any]], Any] | None = None,
) -> dict[str, Any]:
    """Generate candidates, extract forecast features, and score feasible ones.

    Feasibility is a hard pre-filter.  A missing or infeasible candidate set
    produces ``NO_VALID_RECOMMENDATION`` rather than a fabricated score.
    """

    cands = generate_candidates(service, state, target_service)
    rejected: list[dict[str, Any]] = []
    if feasibility_fn is not None:
        check = feasibility_fn(cands)
        feasible_ids = set(check.feasible_action_ids) if hasattr(check, "feasible_action_ids") else set()
        rejected = [
            {"action_id": item.get("action_id"), "reasons": item.get("reasons", [])}
            for item in getattr(check, "rejected", ())
        ]
        cands = [c for c in cands if c.action_id in feasible_ids]
    if not cands:
        return {
            "status": NO_VALID_RECOMMENDATION,
            "ranked": [],
            "raw_forecasts": {},
            "rejected": rejected,
        }

    named = {"baseline": {}} | {f"{c.type.value}:{i}": c.params for i, c in enumerate(cands)}
    raw = forecast_fn(history, past_actions, named)

    levels = ctx["quantile_levels"]
    base = TrajectoryBundle(None, raw["baseline"], levels)
    rows = []
    for i, c in enumerate(cands):
        key = f"{c.type.value}:{i}"
        f = extract_features(base, TrajectoryBundle(c, raw[key], levels), limits)
        if f.shape[0] != len(FEATURE_NAMES):
            raise FeatureSchemaError(
                f"feature dimension mismatch: {f.shape[0]} != {len(FEATURE_NAMES)}"
            )
        rows.append((c, key, f))

    X = torch.tensor(np.stack([r[2] for r in rows]), dtype=torch.float32)
    if X.shape[1] != len(FEATURE_NAMES):
        raise FeatureSchemaError(
            f"feature dimension mismatch: {X.shape[1]} != {len(FEATURE_NAMES)}"
        )
    model.eval()
    with torch.no_grad():
        scores = model(X).cpu().numpy()
    if not np.all(np.isfinite(scores)):
        raise FeatureSchemaError("model produced non-finite utility scores")

    order = np.argsort(-scores, kind="stable")
    ranked = [
        {
            "intervention": rows[k][0],
            "forecast_key": rows[k][1],
            "score": float(scores[k]),
            "features": dict(zip(FEATURE_NAMES, map(float, rows[k][2]))),
        }
        for k in order
    ]
    return {
        "status": "RANKING_AVAILABLE",
        "ranked": ranked,
        "raw_forecasts": raw,
        "rejected": rejected,
        "human_approval_required": True,
        "auto_execute": False,
    }


def adapt_chronos_forecasts_to_metrics(
    raw_forecasts: dict[str, np.ndarray],
    *,
    queue_depth_source: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Adapt Chronos-2 metric rows to the NNR METRICS order.

    There is no silent fabricated queue-depth multiplier.  A 5-row forecast
    is accepted only when the caller supplies an explicit, documented
    ``queue_depth_source`` callable that derives the queue-depth row.
    """

    adapted: dict[str, np.ndarray] = {}
    for name, arr in raw_forecasts.items():
        if arr.shape[0] == len(METRICS):
            adapted[name] = arr
        elif arr.shape[0] == 5 and queue_depth_source is not None:
            q_depth = np.maximum(0.0, queue_depth_source(arr))
            adapted[name] = np.concatenate([arr, q_depth], axis=0)
        elif arr.shape[0] == 5:
            raise FeatureSchemaError(
                f"candidate '{name}' has 5 metric rows; an explicit "
                "queue_depth_source is required (no silent multiplier fallback)"
            )
        else:
            raise FeatureSchemaError(
                f"Unexpected metric count {arr.shape[0]} for candidate '{name}'."
            )
    return adapted
