"""Dataset loading (Lemma-RCA Cloud_Computing_Original & Parquet), cleaning, and episode splitting."""

from __future__ import annotations

import gzip
import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from chronous.schemas import ACTIONS, FREQ, MIN_LEN, TARGETS


def clean_and_resample(
    df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
    actions: Sequence[str] = ACTIONS,
    freq: str = FREQ,
    min_len: int = MIN_LEN,
) -> pd.DataFrame:
    """Clean, resample per item_id, interpolate short target gaps, and forward-fill actions."""
    required_cols = {"episode_id", "timestamp", "service", *targets, *actions}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for Chronos-2: {sorted(missing)}")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
    work = work.dropna(subset=["timestamp"])
    work["item_id"] = work["episode_id"].astype(str) + "_" + work["service"].astype(str)

    cleaned_groups: list[pd.DataFrame] = []
    for item_id, group in work.groupby("item_id", sort=False):
        ep_id = str(group["episode_id"].iloc[0])
        svc = str(group["service"].iloc[0])
        g = group.sort_values("timestamp").set_index("timestamp")
        g = g[~g.index.duplicated(keep="last")].resample(freq).mean(numeric_only=True)
        for col in targets:
            g[col] = pd.to_numeric(g[col], errors="coerce").interpolate(limit=3)
        for col in actions:
            g[col] = pd.to_numeric(g[col], errors="coerce").ffill()
        g = g.reset_index()
        g["item_id"] = item_id
        g["episode_id"] = ep_id
        g["service"] = svc
        cleaned_groups.append(g)

    if not cleaned_groups:
        return pd.DataFrame(columns=["timestamp", "item_id", "episode_id", "service", *targets, *actions])

    out = pd.concat(cleaned_groups, ignore_index=True)
    out = out.dropna(subset=[*targets, *actions]).reset_index(drop=True)
    if out.empty:
        return out

    out = out.groupby("item_id").filter(lambda g: len(g) >= min_len).reset_index(drop=True)
    return out


def split_by_episode(
    df: pd.DataFrame,
    *,
    test_size: float = 0.3,
    seed: int = 42,
    held_out_service: str | None = None,
    group_col: str = "episode_id",
    fail_on_insufficient_groups: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Split strictly by group (episode_id or scenario_family) with disjointness guarantees."""
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if "episode_id" not in df.columns or df["episode_id"].isna().any():
        raise ValueError("Missing or null episode_id values detected; failing closed.")
    if (df["episode_id"].astype(str).str.strip() == "").any():
        raise ValueError("Blank episode_id values detected; failing closed.")
    if group_col not in df.columns or df[group_col].isna().any():
        raise ValueError(f"Missing or null group column '{group_col}'; failing closed.")

    gen_df: pd.DataFrame | None = None
    work = df
    if held_out_service and "service" in df.columns:
        gen_df = df[df["service"] == held_out_service].copy()
        work = df[df["service"] != held_out_service].copy()

    # Check if an episode_id spans multiple scenario families when grouping by scenario_family
    groups = sorted(work[group_col].astype(str).unique().tolist())
    if len(groups) < 3:
        if fail_on_insufficient_groups:
            raise ValueError(
                f"At least 3 independent '{group_col}' groups are required for disjoint "
                f"train/val/test splits, got {len(groups)}."
            )
        return work.copy(), work.iloc[0:0].copy(), work.iloc[0:0].copy(), gen_df

    train_grp, tmp_grp = train_test_split(groups, test_size=test_size, random_state=seed)
    if len(tmp_grp) < 2:
        # Move one group from train if needed so val and test are strictly disjoint
        if len(train_grp) < 2:
            raise ValueError("Insufficient groups to form disjoint train, validation, and test splits.")
        tmp_grp = list(tmp_grp) + [train_grp.pop()]
    val_grp, test_grp = train_test_split(tmp_grp, test_size=0.5, random_state=seed)

    train_df = work[work[group_col].astype(str).isin(train_grp)].reset_index(drop=True)
    val_df = work[work[group_col].astype(str).isin(val_grp)].reset_index(drop=True)
    test_df = work[work[group_col].astype(str).isin(test_grp)].reset_index(drop=True)

    audit = audit_group_split(train_df, val_df, test_df, group_col=group_col)
    if not audit["passed"]:
        raise ValueError(f"Group split audit failed: {audit['issues']}")
    return train_df, val_df, test_df, gen_df


def audit_group_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    group_col: str = "episode_id",
    check_scenario_family: bool = True,
) -> dict[str, Any]:
    """Audit train/val/test splits for episode/group disjointness and scenario-family leakage."""
    issues: list[str] = []
    splits = {"train": train_df, "val": val_df, "test": test_df}
    ep_sets: dict[str, set[str]] = {}
    grp_sets: dict[str, set[str]] = {}
    fam_sets: dict[str, set[str]] = {}

    for name, sdf in splits.items():
        if sdf.empty:
            issues.append(f"empty_split:{name}")
            ep_sets[name] = set()
            grp_sets[name] = set()
            fam_sets[name] = set()
            continue
        if "episode_id" not in sdf.columns or sdf["episode_id"].isna().any():
            issues.append(f"missing_episode_id_in:{name}")
            ep_sets[name] = set()
        else:
            ep_sets[name] = set(sdf["episode_id"].astype(str).unique())

        if group_col in sdf.columns and not sdf[group_col].isna().any():
            grp_sets[name] = set(sdf[group_col].astype(str).unique())
        else:
            issues.append(f"missing_group_col_{group_col}_in:{name}")
            grp_sets[name] = set()

        if "scenario_family" in sdf.columns:
            fam_sets[name] = set(sdf["scenario_family"].dropna().astype(str).unique())
        else:
            fam_sets[name] = set()

    ep_overlaps = {
        "train_val": sorted(ep_sets["train"] & ep_sets["val"]),
        "train_test": sorted(ep_sets["train"] & ep_sets["test"]),
        "val_test": sorted(ep_sets["val"] & ep_sets["test"]),
    }
    for k, ov in ep_overlaps.items():
        if ov:
            issues.append(f"episode_overlap_{k}:{ov}")

    grp_overlaps = {
        "train_val": sorted(grp_sets["train"] & grp_sets["val"]),
        "train_test": sorted(grp_sets["train"] & grp_sets["test"]),
        "val_test": sorted(grp_sets["val"] & grp_sets["test"]),
    }
    for k, ov in grp_overlaps.items():
        if ov:
            issues.append(f"group_overlap_{k}:{ov}")

    fam_overlaps = {
        "train_val": sorted(fam_sets["train"] & fam_sets["val"]),
        "train_test": sorted(fam_sets["train"] & fam_sets["test"]),
        "val_test": sorted(fam_sets["val"] & fam_sets["test"]),
    }
    if check_scenario_family and any(fam_overlaps.values()):
        for k, ov in fam_overlaps.items():
            if ov:
                issues.append(f"scenario_family_overlap_{k}:{ov}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "group_col": group_col,
        "unique_incidents_per_split": {k: len(v) for k, v in ep_sets.items()},
        "row_counts_per_split": {k: int(len(v)) for k, v in splits.items()},
        "episode_overlaps": ep_overlaps,
        "group_overlaps": grp_overlaps,
        "scenario_family_overlaps": fam_overlaps if any(fam_sets.values()) else None,
        "split_episodes": {k: sorted(v) for k, v in ep_sets.items()},
    }


def persist_split_manifest(
    output_path: str | Path,
    *,
    audit: dict[str, Any],
    dataset_hash: str,
    seed: int,
    window_counts_per_split: dict[str, int] | None = None,
) -> Path:
    """Persist deterministic split assignments and audit evidence to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_hash": dataset_hash,
        "seed": int(seed),
        "group_col": audit["group_col"],
        "passed": bool(audit["passed"]),
        "issues": list(audit["issues"]),
        "unique_incidents_per_split": audit["unique_incidents_per_split"],
        "row_counts_per_split": audit["row_counts_per_split"],
        "window_counts_per_split": window_counts_per_split or {},
        "episode_overlaps": audit["episode_overlaps"],
        "scenario_family_overlaps": audit["scenario_family_overlaps"],
        "split_episodes": audit["split_episodes"],
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def compute_training_normalization_stats(
    train_df: pd.DataFrame,
    *,
    targets: Sequence[str] = TARGETS,
) -> dict[str, dict[str, float | bool]]:
    """Compute per-target normalization statistics EXCLUSIVELY from the training split."""
    if train_df.empty:
        raise ValueError("Cannot compute training normalization stats from an empty training DataFrame.")
    stats: dict[str, dict[str, float | bool]] = {}
    for t in targets:
        if t not in train_df.columns:
            continue
        vals = pd.to_numeric(train_df[t], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            stats[t] = {"mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0, "constant_or_near_constant": True, "n": 0}
            continue
        std_v = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
        q75, q25 = np.percentile(vals, [75, 25])
        iqr_v = float(q75 - q25)
        stats[t] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(std_v, 6),
            "median": round(float(np.median(vals)), 6),
            "iqr": round(iqr_v, 6),
            "constant_or_near_constant": bool(std_v <= 1e-9 or iqr_v <= 1e-9),
            "n": int(len(vals)),
        }
    return stats


def validate_chronos_dataset_provenance(
    source: str | Path,
    *,
    dataset_kind: str = "observational",
    for_training: bool = True,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify dataset provenance and block exploratory Stage 9C pilot data from training."""
    valid_kinds = {"observational", "measured_intervention_outcome"}
    if dataset_kind not in valid_kinds:
        return False, f"invalid_dataset_kind:{dataset_kind}", {}

    path = Path(source)
    # Check if this is a Stage 9C dataset directory with experiment_manifest.json
    manifest_path = path / "processed" / "experiment_manifest.json"
    if manifest_path.exists():
        from validation.stage9c_runner import validate_dataset_for_training

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if for_training:
            ok, reason = validate_dataset_for_training(path)
            if not ok:
                return False, reason, {"dataset_kind": "measured_intervention_outcome", "manifest": manifest}
        return True, "provenance_verified", {"dataset_kind": "measured_intervention_outcome", "manifest": manifest}

    if "stage9c_pilot" in path.as_posix().lower() and for_training:
        return False, "training_rejected:stage9c_exploratory_pilot_requires_explicit_validation", {}

    if not path.exists():
        return False, f"missing_dataset_source:{path.as_posix()}", {}

    return True, "provenance_verified", {"dataset_kind": dataset_kind, "source": str(path.as_posix())}


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic hash of the cleaned dataset for model versioning."""
    summary = f"{len(df)}:{list(df.columns)}:{df['episode_id'].nunique() if 'episode_id' in df else 0}"
    return hashlib.sha256(summary.encode("utf-8")).hexdigest()[:12]


def _extract_metric_records_from_json(
    payload: object,
    *,
    episode_id: str,
    fault_active: float,
) -> list[dict[str, object]]:
    """Best-effort adapter mapping Lemma-RCA Cloud_Computing_Original JSON metrics to Chronos schema."""
    rows: list[dict[str, object]] = []
    if isinstance(payload, dict):
        # Format 1: {entity_or_service: [{timestamp, cpu, ...}, ...]} or {metric_name: {ts: val}}
        for key, val in payload.items():
            if isinstance(val, list):
                for idx, item in enumerate(val):
                    if isinstance(item, dict):
                        ts = item.get("timestamp") or item.get("time") or (1700000000 + idx * 5)
                        rows.append(
                            {
                                "episode_id": episode_id,
                                "timestamp": ts,
                                "service": str(item.get("service", key)),
                                "cpu": float(item.get("cpu", item.get("cpu_usage", 0.0))),
                                "mem": float(item.get("mem", item.get("memory_usage", 0.0))),
                                "latency_p95": float(item.get("latency_p95", item.get("latency", 0.0))),
                                "error_rate": float(item.get("error_rate", item.get("errors", 0.0))),
                                "rps": float(item.get("rps", item.get("load", 0.0))),
                                "replicas": float(item.get("replicas", 1.0)),
                                "cpu_limit": float(item.get("cpu_limit", 1.0)),
                                "mem_limit": float(item.get("mem_limit", 512.0)),
                                "fault_active": float(item.get("fault_active", fault_active)),
                            }
                        )
    elif isinstance(payload, list):
        for idx, item in enumerate(payload):
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("time") or (1700000000 + idx * 5)
                rows.append(
                    {
                        "episode_id": episode_id,
                        "timestamp": ts,
                        "service": str(item.get("service", "cloud-node")),
                        "cpu": float(item.get("cpu", item.get("cpu_usage", 0.0))),
                        "mem": float(item.get("mem", item.get("memory_usage", 0.0))),
                        "latency_p95": float(item.get("latency_p95", item.get("latency", 0.0))),
                        "error_rate": float(item.get("error_rate", item.get("errors", 0.0))),
                        "rps": float(item.get("rps", item.get("load", 0.0))),
                        "replicas": float(item.get("replicas", 1.0)),
                        "cpu_limit": float(item.get("cpu_limit", 1.0)),
                        "mem_limit": float(item.get("mem_limit", 512.0)),
                        "fault_active": float(item.get("fault_active", fault_active)),
                    }
                )
    return rows


def _parse_cloudwatch_gz_members(
    zf: zipfile.ZipFile,
    *,
    episode_id: str,
    max_gz_files: int = 30,
) -> list[dict[str, object]]:
    """Parse /Metrics/pod/**/*.gz JSON-lines from Lemma-RCA Cloud_Computing_Original."""
    gz_files = [
        n for n in zf.namelist() if "/Metrics/pod/" in n and n.endswith(".gz")
    ][:max_gz_files]

    # Bucket by (service, 60s-rounded timestamp) to assemble multivariate rows
    buckets: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "cpu": 0.0,
            "mem": 0.0,
            "latency_p95": 0.0,
            "error_rate": 0.0,
            "rps": 0.0,
            "replicas": 1.0,
            "cpu_limit": 1.0,
            "mem_limit": 512.0,
            "fault_active": 1.0,
        }
    )

    for member in gz_files:
        try:
            with zf.open(member) as raw:
                text = gzip.decompress(raw.read()).decode("utf-8", errors="replace")
        except Exception:
            continue

        for line in text.splitlines():
            line = line.strip()
            if not line or " " not in line:
                continue
            ts_str, js_str = line.split(" ", 1)
            try:
                obj = json.loads(js_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            pod = str(obj.get("PodName") or obj.get("Service") or "cloud-pod")
            service = pod.split("-")[0] if "-" in pod else pod
            # Truncate to minute/15s-friendly ISO prefix (first 16 chars = YYYY-MM-DDTHH:MM)
            ts_bucket = ts_str[:16] + ":00Z"
            b = buckets[(service, ts_bucket)]

            for k, v in obj.items():
                if not isinstance(v, (int, float)):
                    continue
                kl = k.lower()
                if "cpu" in kl:
                    b["cpu"] = float(v)
                elif "memory_working_set" in kl or "mem" in kl and "fail" not in kl:
                    b["mem"] = float(v)
                elif "fail" in kl or "error" in kl:
                    b["error_rate"] += float(v)
                elif "network_rx" in kl or "receive" in kl or "rps" in kl:
                    b["rps"] = float(v)
                elif "latency" in kl or "duration" in kl:
                    b["latency_p95"] = float(v)

    return [
        {
            "episode_id": episode_id,
            "timestamp": ts_bucket,
            "service": service,
            **vals,
        }
        for (service, ts_bucket), vals in buckets.items()
    ]


def load_cloud_computing_dataset(
    data_dir: str | Path = "data/Cloud_Computing_Original",
    *,
    max_archives: int | None = None,
) -> pd.DataFrame:
    """Load Lemma-RCA-NEC/Cloud_Computing_Original zip/gz/parquet files into a unified DataFrame."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    all_rows: list[dict[str, object]] = []
    zip_files = sorted(root.glob("*.zip"))
    if max_archives is not None:
        zip_files = zip_files[:max_archives]

    for zpath in zip_files:
        episode_id = zpath.stem
        with zipfile.ZipFile(zpath, "r") as zf:
            all_rows.extend(_parse_cloudwatch_gz_members(zf, episode_id=episode_id))

    # Also support already-extracted Parquet files
    for pq_path in sorted(root.rglob("*.parquet")):
        df_pq = pd.read_parquet(pq_path)
        if not df_pq.empty:
            all_rows.extend(df_pq.to_dict(orient="records"))

    return pd.DataFrame(all_rows)


def load_rcaeval_dataset(
    data_dir: str | Path = "data/RCAEval",
    *,
    max_incidents: int = 30,
) -> pd.DataFrame:
    """Load multi-episode RCAEval metrics.parquet files into Chronos-2 schema.

    Selects diverse fault episodes (cpu, mem, delay, loss, disk) where
    target metrics have non-zero variance and sets fault_active from inject_time.txt.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"RCAEval directory not found: {root}")

    candidates = sorted(root.glob("*/metrics.parquet"))
    if not candidates:
        return pd.DataFrame()

    # Round-robin across fault types for diverse multi-scenario coverage
    by_fault: dict[str, list[Path]] = defaultdict(list)
    for pq in candidates:
        parts = pq.parent.name.split("_")
        fault = parts[-2] if len(parts) >= 4 else "unknown"
        by_fault[fault].append(pq)

    selected: list[Path] = []
    fault_keys = sorted(by_fault.keys())
    idx = 0
    while len(selected) < max_incidents and any(by_fault.values()):
        fk = fault_keys[idx % len(fault_keys)]
        if by_fault[fk]:
            selected.append(by_fault[fk].pop(0))
        idx += 1

    frames: list[pd.DataFrame] = []
    for pq_path in selected:
        ep_dir = pq_path.parent
        ep_id = ep_dir.name
        inject_file = ep_dir / "inject_time.txt"
        inject_ts = None
        if inject_file.exists():
            try:
                inject_ts = int(inject_file.read_text(encoding="utf-8").strip())
            except ValueError:
                inject_ts = None

        df_raw = pd.read_parquet(pq_path)
        if df_raw.empty or "time" not in df_raw.columns:
            continue

        # Identify services that have at least cpu + latency or mem
        services = sorted(
            {
                col.rsplit("_", 1)[0]
                for col in df_raw.columns
                if col.endswith("_cpu") or col.endswith("_latency")
            }
        )
        # Keep up to 4 services per episode with non-trivial variance
        kept = 0
        for svc in services:
            cpu_col = f"{svc}_cpu"
            mem_col = f"{svc}_mem"
            lat_col = f"{svc}_latency"
            load_col = f"{svc}_load"
            err_col = f"{svc}_error" if f"{svc}_error" in df_raw.columns else "frontend_error"

            if lat_col not in df_raw.columns or cpu_col not in df_raw.columns:
                continue
            lat_series = pd.to_numeric(df_raw[lat_col], errors="coerce").fillna(0.0)
            cpu_series = pd.to_numeric(df_raw[cpu_col], errors="coerce").fillna(0.0)
            if float(lat_series.std()) <= 1e-9 or float(cpu_series.std()) <= 1e-9:
                continue

            mem_vals = (
                pd.to_numeric(df_raw[mem_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                if mem_col in df_raw.columns
                else np.zeros(len(df_raw), dtype=float)
            )
            if mem_vals.max() > 1e5:
                mem_vals = mem_vals / (1024.0 * 1024.0)  # bytes -> MB
            lat_vals = lat_series.to_numpy(dtype=float)
            if lat_vals.max() < 20.0:
                lat_vals = lat_vals * 1000.0  # seconds -> ms

            ts_series = pd.to_datetime(df_raw["time"], unit="s", utc=True)
            fault_vec = (
                (df_raw["time"] >= inject_ts).astype(float)
                if inject_ts is not None
                else np.zeros(len(df_raw), dtype=float)
            )
            ep_df = pd.DataFrame(
                {
                    "episode_id": ep_id,
                    "timestamp": ts_series,
                    "service": svc,
                    "cpu": cpu_series.to_numpy(dtype=float),
                    "mem": mem_vals,
                    "latency_p95": lat_vals,
                    "error_rate": pd.to_numeric(df_raw[err_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    if err_col in df_raw.columns
                    else np.zeros(len(df_raw), dtype=float),
                    "rps": pd.to_numeric(df_raw[load_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                    if load_col in df_raw.columns
                    else np.zeros(len(df_raw), dtype=float),
                    "replicas": np.ones(len(df_raw), dtype=float),
                    "cpu_limit": np.ones(len(df_raw), dtype=float),
                    "mem_limit": np.full(len(df_raw), 512.0, dtype=float),
                    "fault_active": fault_vec,
                }
            )
            frames.append(ep_df)
            kept += 1
            if kept >= 4:
                break

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
