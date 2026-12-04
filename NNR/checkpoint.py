"""Verified, fail-closed checkpoint loading for UtilityMLP.

There is no random-weight fallback.  A checkpoint is usable only when every
required item of evidence is present and internally consistent; a manually
assigned ``eval_verified`` flag is ignored and recomputed from the checks.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from NNR.enums import INTERVENTION_ENUM_VERSION
from NNR.model import ARCHITECTURE_VERSION, UtilityMLP
from NNR.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

DEFAULT_NNR_CHECKPOINT = "models/causaltwin_nnr_v1/utility_mlp.pt"


class NNRCheckpointError(RuntimeError):
    """Explicit failure returned instead of a random/unverified model."""


@dataclass(frozen=True)
class CheckpointVerification:
    """Result of verifying a checkpoint and all of its required evidence."""

    verified: bool
    status: str
    issues: tuple[str, ...] = ()
    checkpoint_path: str = ""
    checkpoint_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    eval_report: dict[str, Any] = field(default_factory=dict)
    state_dict: dict[str, Any] = field(default_factory=dict)

    @property
    def eval_verified(self) -> bool:
        """Computed verification status, never a caller-supplied flag."""

        return self.verified


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, issues: list[str], label: str) -> dict[str, Any]:
    if not path.exists():
        issues.append(f"missing {label}: {path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"unreadable {label}: {path} ({exc})")
        return {}
    if not isinstance(data, dict):
        issues.append(f"{label} must be a JSON object: {path}")
        return {}
    return data


def verify_nnr_checkpoint(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> CheckpointVerification:
    """Verify checkpoint existence, integrity, schema, provenance and eval.

    The function fails closed: any missing or inconsistent item produces
    ``eval_verified=False`` with explicit issues.  It never reads a caller's
    ``eval_verified`` flag as evidence.
    """

    issues: list[str] = []
    ckpt_path = Path(path or DEFAULT_NNR_CHECKPOINT)
    if not ckpt_path.exists():
        return CheckpointVerification(
            verified=False,
            status="checkpoint_missing",
            issues=(f"missing checkpoint: {ckpt_path}",),
            checkpoint_path=str(ckpt_path),
        )
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return CheckpointVerification(
            verified=False,
            status="checkpoint_unreadable",
            issues=(f"checkpoint is not a readable non-empty file: {ckpt_path}",),
            checkpoint_path=str(ckpt_path),
        )

    checksum = _sha256(ckpt_path)
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any load failure must fail closed
        return CheckpointVerification(
            verified=False,
            status="checkpoint_corrupt",
            issues=(f"unreadable/corrupt checkpoint: {exc}",),
            checkpoint_path=str(ckpt_path),
            checkpoint_hash=checksum,
        )
    if not isinstance(state, dict):
        return CheckpointVerification(
            verified=False,
            status="checkpoint_corrupt",
            issues=("checkpoint state must be a state-dict mapping",),
            checkpoint_path=str(ckpt_path),
            checkpoint_hash=checksum,
        )

    # 3 & 4. Keys must match the architecture and tensor dimensions must match.
    model = model_factory()
    expected = model.state_dict()
    missing_keys = sorted(set(expected) - set(state))
    extra_keys = sorted(set(state) - set(expected))
    if missing_keys:
        issues.append(f"state-dict keys missing: {missing_keys}")
    if extra_keys:
        issues.append(f"unexpected state-dict keys: {extra_keys}")
    dim_issues: list[str] = []
    for key, tensor in state.items():
        if key not in expected:
            continue
        if not isinstance(tensor, torch.Tensor):
            dim_issues.append(f"{key} is not a tensor")
            continue
        if tuple(tensor.shape) != tuple(expected[key].shape):
            dim_issues.append(
                f"{key} shape {tuple(tensor.shape)} != expected {tuple(expected[key].shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            dim_issues.append(f"{key} contains NaN/inf")
    issues.extend(dim_issues)
    if not missing_keys and not extra_keys and not dim_issues:
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:  # noqa: BLE001
            issues.append(f"strict state-dict load failed: {exc}")

    metadata = _read_json(ckpt_path.parent / "metadata.json", issues, "metadata")
    if metadata:
        # 5. Architecture version.
        if metadata.get("architecture_version") != ARCHITECTURE_VERSION:
            issues.append(
                f"architecture version mismatch: "
                f"{metadata.get('architecture_version')!r} != {ARCHITECTURE_VERSION!r}"
            )
        # 6. Feature schema.
        schema = metadata.get("feature_schema")
        if not isinstance(schema, dict):
            issues.append("missing feature_schema in metadata")
        else:
            if schema.get("version") != FEATURE_SCHEMA_VERSION:
                issues.append(
                    f"feature schema version mismatch: {schema.get('version')!r}"
                )
            if list(schema.get("features", [])) != list(FEATURE_NAMES):
                issues.append("feature schema names/order do not match FEATURE_NAMES")
            if schema.get("n_in") != len(FEATURE_NAMES):
                issues.append("feature schema n_in mismatch")
        # 7. Intervention enum version.
        if metadata.get("intervention_enum_version") != INTERVENTION_ENUM_VERSION:
            issues.append(
                f"intervention enum version mismatch: "
                f"{metadata.get('intervention_enum_version')!r}"
            )
        # 8 & 9. Provenance and split manifest.
        provenance = metadata.get("dataset_provenance")
        if not isinstance(provenance, dict) or not provenance:
            issues.append("missing dataset provenance")
        else:
            if provenance.get("training_eligible") is not True:
                issues.append("checkpoint provenance is not training_eligible")
            if provenance.get("evidence_status") == "exploratory_pilot":
                issues.append("checkpoint provenance is exploratory_pilot")
            if not provenance.get("sources"):
                issues.append("missing dataset provenance sources")
            if not provenance.get("data_hash"):
                issues.append("missing provenance data_hash")
        split_path = metadata.get("split_manifest_path")
        if not split_path:
            issues.append("missing split_manifest_path")
        else:
            sm = _read_json(Path(split_path), issues, "split manifest")
            if sm:
                if sm.get("passed") is not True:
                    issues.append("split manifest audit failed")
                if not sm.get("splits"):
                    issues.append("split manifest has no splits")
                if int(sm.get("n_independent_groups", 0)) < 3:
                    issues.append("insufficient independent episodes in split manifest")
                if sm.get("dataset_hash") and provenance and sm.get("dataset_hash") != provenance.get("data_hash"):
                    issues.append("split manifest dataset_hash mismatch")
        # 10. Checkpoint hash.
        recorded = metadata.get("checkpoint_hash_sha256")
        if not recorded:
            issues.append("missing checkpoint hash in metadata")
        elif str(recorded).lower() != checksum:
            issues.append(
                f"checkpoint hash mismatch: {recorded} != {checksum}"
            )

        # 11. Evaluation report must be present and internally consistent.
        eval_path = metadata.get("evaluation_report_path")
        if not eval_path:
            issues.append("missing evaluation_report_path")
        else:
            report = _read_json(Path(eval_path), issues, "evaluation report")
            if report:
                _check_eval_report(report, checksum, issues, metadata, provenance)
    else:
        # Metadata is mandatory; all version/provenance checks depend on it.
        issues.append("metadata.json is required for checkpoint verification")

    verified = not issues
    status = (
        "checkpoint_verified"
        if verified
        else "checkpoint_unverified"
    )
    return CheckpointVerification(
        verified=verified,
        status=status,
        issues=tuple(issues),
        checkpoint_path=str(ckpt_path),
        checkpoint_hash=checksum,
        metadata=metadata,
        eval_report=_read_json(
            Path(metadata.get("evaluation_report_path", "")), [], "evaluation report"
        ) if metadata.get("evaluation_report_path") else {},
        state_dict=state,
    )


def _check_eval_report(
    report: dict[str, Any],
    checksum: str,
    issues: list[str],
    metadata: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> None:
    """Check that an evaluation report is complete, provenant and fresh."""

    report_hash = report.get("checkpoint_hash_sha256")
    if not report_hash:
        issues.append("missing checkpoint hash in evaluation report")
    elif str(report_hash).lower() != checksum:
        issues.append("evaluation report checkpoint hash mismatch")

    if provenance and report.get("data_hash") != provenance.get("data_hash"):
        issues.append("evaluation report dataset provenance hash mismatch")

    generated_at = _parse_timestamp(report.get("generated_at"))
    saved_at = _parse_timestamp((metadata or {}).get("saved_at"))
    if generated_at is None or saved_at is None:
        issues.append("missing verification timestamps (staleness check)")
    elif generated_at < saved_at:
        issues.append("evaluation report is stale (generated before checkpoint save)")

    metrics = report.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        issues.append("missing evaluation metrics")
    else:
        for key in ("ndcg_at_1", "ndcg_at_3", "pairwise_accuracy"):
            value = metrics.get(key)
            if value is None or not isinstance(value, (int, float)):
                issues.append(f"missing/invalid metric in evaluation report: {key}")
                continue
            if value != value or value in (float("inf"), float("-inf")):
                issues.append(f"non-finite metric in evaluation report: {key}")
    if report.get("status") not in ("VERIFIED", "NOT_VERIFIED"):
        issues.append("evaluation report status missing/invalid")
    if report.get("status") == "NOT_VERIFIED" or metrics is None:
        issues.append("evaluation gate did not pass")
    if int(report.get("n_independent_episodes", 0)) < 3:
        issues.append("evaluation report has insufficient independent episodes")
    if any(issue in str(report.get("issues", "")) for issue in ("NOT_VERIFIED", "NO_VALID_RECOMMENDATION")):
        issues.append("evaluation report contains unresolved verification failures")


def load_verified_nnr_checkpoint(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> UtilityMLP:
    """Load a UtilityMLP only from a fully verified checkpoint.

    Raises :class:`NNRCheckpointError` instead of returning a freshly
    initialized (random-weight) model.
    """

    verification = verify_nnr_checkpoint(path, model_factory=model_factory)
    if not verification.verified:
        raise NNRCheckpointError(
            "refusing to load NNR checkpoint: "
            + "; ".join(verification.issues)
        )
    model = model_factory()
    model.load_state_dict(verification.state_dict, strict=True)
    model.eval()
    return model


def load_nnr_checkpoint_for_tests(
    path: str | None = None,
    *,
    model_factory: Any = UtilityMLP,
) -> UtilityMLP:
    """Explicitly unverified loading for offline unit tests only.

    Models returned by this helper are marked ``nnr_test_only`` and must
    never be reported as actual NNR performance or used in a production
    request path.
    """

    ckpt_path = Path(path or DEFAULT_NNR_CHECKPOINT)
    if not ckpt_path.exists():
        raise NNRCheckpointError(f"missing checkpoint for test: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = model_factory()
    model.load_state_dict(state, strict=True)
    setattr(model, "nnr_test_only", True)
    model.eval()
    return model
