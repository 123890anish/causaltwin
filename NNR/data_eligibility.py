"""Training-eligibility gate for intervention evidence used by NNR.

The reconciled Stage 9C pilot and follow-up datasets are exploratory and
``training_eligible=false``.  This module inspects the actual manifests and
refuses to open a training path when sufficient approved evidence is absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TRAINING_BLOCKED_STATUS = "NNR_TRAINING_BLOCKED_INSUFFICIENT_INTERVENTION_EVIDENCE"
PRESERVED_DATASET_PREFIXES = (
    "stage9c_pilot_v1",
    "stage9c_followup_v1",
    "stage9",
    "stage9b",
)


class NNRTrainingBlocked(RuntimeError):
    """Raised to block NNR training/fine-tuning on insufficient evidence."""


@dataclass(frozen=True)
class DatasetEligibility:
    status: str
    eligible_sources: tuple[str, ...] = ()
    ineligible_sources: tuple[tuple[str, str], ...] = ()
    independent_episodes: int = 0
    reasons: tuple[str, ...] = ()
    inspected_paths: tuple[str, ...] = field(default_factory=tuple)

    @property
    def training_allowed(self) -> bool:
        return self.status != TRAINING_BLOCKED_STATUS


def inspect_intervention_datasets(root: str | Path = "data/interventions") -> DatasetEligibility:
    """Read every available intervention manifest without modifying data."""

    root_path = Path(root)
    inspected: list[str] = []
    eligible: list[str] = []
    ineligible: list[tuple[str, str]] = []
    reasons: list[str] = []
    episodes = 0

    if not root_path.exists():
        return DatasetEligibility(
            status=TRAINING_BLOCKED_STATUS,
            reasons=(f"intervention data root missing: {root_path}",),
        )

    for manifest in sorted(root_path.glob("*/processed/experiment_manifest.json")):
        name = manifest.parents[1].name
        inspected.append(str(manifest))
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            ineligible.append((name, f"unreadable manifest: {exc}"))
            continue
        is_eligible = data.get("training_eligible") is True
        evidence = str(data.get("evidence_status") or "")
        if evidence == "exploratory_pilot":
            is_eligible = False
        if is_eligible:
            eligible.append(name)
            episodes += int(data.get("paired_effects_count", 0))
        else:
            reason = str(
                data.get("training_restriction")
                or f"training_eligible={data.get('training_eligible')}, evidence_status={evidence!r}"
            )
            ineligible.append((name, reason))

    # Datasets with no manifest (historical Stage 9 / 9B) cannot be shown to
    # contain measured matched-pair outcomes suitable for NNR training.
    for child in sorted(root_path.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "processed" / "experiment_manifest.json").exists():
            ineligible.append(
                (child.name, "no experiment manifest / provenance available")
            )

    independent_episodes = episodes
    if not eligible:
        reasons.append(
            "no training-eligible intervention dataset with validated matched-pair outcomes"
        )
    if independent_episodes < 3:
        reasons.append(
            "fewer than three independent matched-pair episodes are available; "
            "provide further evidence or statistical justification"
        )
    blocked = bool(reasons) or not eligible
    return DatasetEligibility(
        status=TRAINING_BLOCKED_STATUS if blocked else "NNR_TRAINING_ELIGIBLE",
        eligible_sources=tuple(eligible),
        ineligible_sources=tuple(ineligible),
        independent_episodes=independent_episodes,
        reasons=tuple(reasons),
        inspected_paths=tuple(inspected),
    )


def require_training_evidence(root: str | Path = "data/interventions") -> DatasetEligibility:
    """Raise :class:`NNRTrainingBlocked` unless evidence is sufficient."""

    result = inspect_intervention_datasets(root)
    if not result.training_allowed:
        raise NNRTrainingBlocked(
            f"{result.status}: " + "; ".join(result.reasons)
        )
    return result
