"""Collect Ultralytics YOLO training artifacts into a local staging directory.

This is Step 2 of the EdgeNav experiment artifact persistence workflow. It
discovers (or accepts via ``--run-dir``) a completed YOLO training run, copies
the key artifacts without modifying the source run, verifies file integrity
with SHA-256 hashes, and writes a structured ``metadata.json`` under:

    outputs/artifacts_staging/<experiment_id>/

It does not upload anything to Kaggle (that is handled separately in Step 3).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import yaml


DEFAULT_RUNS_ROOT = Path("runs")
DEFAULT_OUTPUT_ROOT = Path("outputs/artifacts_staging")
DEFAULT_RESULTS_ROOT = Path("results")
REPO_ROOT = Path(__file__).resolve().parent.parent

# Optional post-training comparison CSV stored separately from raw YOLO results.csv.
COMPARISON_CSV_FILENAME = "checkpoint_comparison.csv"
STAGED_ANALYSIS_SUBDIR = Path("analysis")
STAGED_COMPARISON_CSV_REL_PATH = STAGED_ANALYSIS_SUBDIR / COMPARISON_CSV_FILENAME

METADATA_SCHEMA_VERSION = 1
HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB

# Ultralytics detection fitness weights: fitness = 0.1 * mAP50 + 0.9 * mAP50-95.
FITNESS_MAP50_WEIGHT = 0.1
FITNESS_MAP50_95_WEIGHT = 0.9
FITNESS_FORMULA = "0.1 * mAP50 + 0.9 * mAP50-95"
FITNESS_COLUMN_PAIRS = (
    ("metrics/mAP50(B)", "metrics/mAP50-95(B)"),
    ("metrics/mAP50", "metrics/mAP50-95"),
)
MAP50_95_COLUMNS = (
    "metrics/mAP50-95(B)",
    "metrics/mAP50-95",
)

# Map output filename -> relative path inside a YOLO training run directory.
CHECKPOINT_FILES = {
    "best.pt": Path("weights/best.pt"),
    "last.pt": Path("weights/last.pt"),
}
CONFIG_AND_METRICS_FILES = {
    "results.csv": Path("results.csv"),
    "args.yaml": Path("args.yaml"),
}
REQUIRED_FILES = {**CHECKPOINT_FILES, **CONFIG_AND_METRICS_FILES}

# Markers used to recognize a YOLO training run directory during discovery.
RUN_DIR_MARKERS = (
    Path("weights/best.pt"),
    Path("weights/last.pt"),
    Path("weights"),
    Path("results.csv"),
    Path("args.yaml"),
)

EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_experiment_id(experiment_id: str) -> str:
    """Validate that an experiment ID is a safe single path segment."""
    cleaned = experiment_id.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Experiment ID must be a non-empty name (e.g., experiment_01).")
    if not EXPERIMENT_ID_PATTERN.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid experiment ID '{experiment_id}'. Use only letters, digits, "
            "'.', '_', and '-', starting with a letter or digit (no path separators)."
        )
    return cleaned


def is_yolo_run_dir(path: Path) -> bool:
    """Return True if ``path`` looks like an Ultralytics YOLO training run directory."""
    if not path.is_dir() or path.name == "weights":
        return False
    return any((path / marker).exists() for marker in RUN_DIR_MARKERS)


def discover_candidate_runs(runs_root: Path) -> list[Path]:
    """Recursively find unique YOLO training run directories under ``runs_root``."""
    candidates: dict[Path, Path] = {}
    if is_yolo_run_dir(runs_root):
        resolved = runs_root.resolve()
        candidates[resolved] = resolved

    for path in sorted(runs_root.rglob("*")):
        if not path.is_dir():
            continue
        if is_yolo_run_dir(path):
            resolved = path.resolve()
            candidates[resolved] = resolved

    return sorted(candidates.values())


def resolve_run_dir(
    experiment_id: str,
    run_dir: Path | None,
    runs_root: Path,
) -> Path:
    """Resolve and validate the source YOLO training run directory."""
    if run_dir is not None:
        resolved = run_dir.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Specified run directory does not exist: {resolved}")
        if not resolved.is_dir():
            raise NotADirectoryError(f"Specified run path is not a directory: {resolved}")
        return resolved

    search_root = runs_root.expanduser().resolve()
    if not search_root.exists():
        raise FileNotFoundError(
            f"Runs root directory does not exist: {search_root}. "
            "Pass --run-dir explicitly or set --runs-root."
        )
    if not search_root.is_dir():
        raise NotADirectoryError(
            f"Runs root path is not a directory: {search_root}. "
            "Pass --run-dir explicitly or set --runs-root."
        )

    candidates = discover_candidate_runs(search_root)
    exact_matches = [path for path in candidates if path.name == experiment_id]

    if len(exact_matches) == 1:
        return exact_matches[0]

    if len(exact_matches) > 1:
        listing = "\n".join(f"  - {path}" for path in exact_matches)
        raise RuntimeError(
            f"Ambiguous training run for experiment '{experiment_id}': "
            f"found {len(exact_matches)} matching directories:\n{listing}\n"
            "Re-run with --run-dir to select the exact directory."
        )

    if candidates:
        listing = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            f"No YOLO training run named '{experiment_id}' found under {search_root}.\n"
            f"Discovered candidate run directories:\n{listing}\n"
            "Re-run with --run-dir <path> to collect one of these runs."
        )

    raise FileNotFoundError(
        f"No YOLO training runs found under {search_root} for experiment '{experiment_id}'. "
        "Re-run with --run-dir <path>."
    )


def validate_required_files(run_dir: Path) -> dict[str, Path]:
    """Ensure all required checkpoints, results, and config files exist and are non-empty."""
    resolved_files: dict[str, Path] = {}
    missing_checkpoints: list[Path] = []
    missing_other: list[Path] = []
    empty_files: list[Path] = []

    for filename, rel_path in REQUIRED_FILES.items():
        full_path = run_dir / rel_path
        if not full_path.is_file():
            if filename in CHECKPOINT_FILES:
                missing_checkpoints.append(full_path)
            else:
                missing_other.append(full_path)
            continue
        if full_path.stat().st_size == 0:
            empty_files.append(full_path)
            continue
        resolved_files[filename] = full_path

    errors: list[str] = []
    if missing_checkpoints:
        joined = ", ".join(str(p) for p in missing_checkpoints)
        errors.append(f"Missing required checkpoint file(s): {joined}")
    if missing_other:
        joined = ", ".join(str(p) for p in missing_other)
        errors.append(f"Missing required training artifact(s): {joined}")
    if empty_files:
        joined = ", ".join(str(p) for p in empty_files)
        errors.append(f"Empty (0-byte) required file(s): {joined}")

    if errors:
        raise FileNotFoundError(
            f"Run directory '{run_dir}' is incomplete:\n"
            + "\n".join(f"  - {err}" for err in errors)
        )

    return resolved_files


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_git_command(args: list[str], cwd: Path) -> str | None:
    """Run a read-only git command and return stripped stdout, or None if unavailable."""
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = completed.stdout.strip()
    return output or None


def get_git_info(repo_root: Path) -> dict[str, Any]:
    """Return available Git metadata (commit hash, branch, dirty flag) without failing."""
    commit_hash = run_git_command(["rev-parse", "HEAD"], repo_root)
    if commit_hash is None:
        return {
            "commit_hash": None,
            "branch": None,
            "is_dirty": None,
        }

    branch = run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    status_output = run_git_command(["status", "--porcelain"], repo_root)
    is_dirty = bool(status_output) if status_output is not None else None
    return {
        "commit_hash": commit_hash,
        "branch": branch,
        "is_dirty": is_dirty,
    }


def make_json_safe(value: Any) -> Any:
    """Recursively convert parsed YAML values into strictly valid JSON values."""
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def load_training_config(args_yaml_path: Path) -> dict[str, Any]:
    """Parse ``args.yaml`` into a JSON-serializable dictionary."""
    try:
        with args_yaml_path.open("r", encoding="utf-8") as handle:
            parsed = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse training config '{args_yaml_path}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Expected a YAML mapping in '{args_yaml_path}', got {type(parsed).__name__}."
        )
    return make_json_safe(parsed)


def parse_float(raw: str | None) -> float | None:
    """Parse a finite float from a CSV cell, returning None otherwise."""
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_epoch(raw: str | None) -> int | float | None:
    """Parse an epoch value as int when integral, otherwise float or None."""
    value = parse_float(raw)
    if value is None:
        return None
    return int(value) if value.is_integer() else value


def extract_validation_metrics(results_csv_path: Path) -> dict[str, Any]:
    """Extract available validation metrics and validation losses from ``results.csv``."""
    try:
        with results_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"No header row found in '{results_csv_path}'.")

            raw_fieldnames = list(reader.fieldnames)
            fieldnames = [name.strip() for name in raw_fieldnames]
            rows: list[dict[str, str]] = []
            for raw_row in reader:
                cleaned_row = {
                    (key.strip() if key is not None else ""): (
                        value.strip() if value is not None else ""
                    )
                    for key, value in raw_row.items()
                }
                if any(cleaned_row.values()):
                    rows.append(cleaned_row)
    except csv.Error as exc:
        raise ValueError(f"Failed to parse metrics CSV '{results_csv_path}': {exc}") from exc

    metric_columns = [name for name in fieldnames if name.startswith("metrics/")]
    val_loss_columns = [name for name in fieldnames if name.startswith("val/")]
    epoch_column = "epoch" if "epoch" in fieldnames else None

    def summarize_row(row: dict[str, str]) -> dict[str, Any]:
        return {
            "epoch": parse_epoch(row.get(epoch_column)) if epoch_column else None,
            "metrics": {col: parse_float(row.get(col)) for col in metric_columns},
            "val_losses": {col: parse_float(row.get(col)) for col in val_loss_columns},
        }

    final_epoch = summarize_row(rows[-1]) if rows else None

    # Prefer matched Ultralytics detection headers (B), falling back to unsuffixed pairs.
    fitness_columns = next(
        (
            pair
            for pair in FITNESS_COLUMN_PAIRS
            if pair[0] in metric_columns and pair[1] in metric_columns
        ),
        None,
    )
    best_epoch_by_fitness: dict[str, Any] | None = None
    if fitness_columns and rows:
        map50_col, map50_95_col = fitness_columns
        fitness_rows: list[tuple[float, dict[str, str]]] = []
        for row in rows:
            map50 = parse_float(row.get(map50_col))
            map50_95 = parse_float(row.get(map50_95_col))
            if map50 is None or map50_95 is None:
                continue
            fitness = (
                FITNESS_MAP50_WEIGHT * map50
                + FITNESS_MAP50_95_WEIGHT * map50_95
            )
            if math.isfinite(fitness):
                fitness_rows.append((fitness, row))
        if fitness_rows:
            best_fitness, best_fitness_row = max(fitness_rows, key=lambda item: item[0])
            best_epoch_by_fitness = {
                "selection_criterion": "highest_fitness",
                "selection_metric": "fitness",
                "fitness_formula": FITNESS_FORMULA,
                "source_columns": {
                    "map50": map50_col,
                    "map50_95": map50_95_col,
                },
                "fitness": best_fitness,
                **summarize_row(best_fitness_row),
            }

    map50_95_column = next(
        (col for col in MAP50_95_COLUMNS if col in metric_columns),
        None,
    )
    best_map50_95_row: dict[str, str] | None = None
    best_epoch_by_map50_95: dict[str, Any] | None = None
    if map50_95_column and rows:
        scored_rows = [
            (score, row)
            for row in rows
            if (score := parse_float(row.get(map50_95_column))) is not None
        ]
        if scored_rows:
            _, best_map50_95_row = max(scored_rows, key=lambda item: item[0])
            best_epoch_by_map50_95 = {
                "selection_criterion": "highest_map50_95",
                "selection_metric": map50_95_column,
                **summarize_row(best_map50_95_row),
            }

    # Preserve legacy field with its prior selection behavior (highest mAP50-95).
    best_epoch_legacy = (
        {
            "selection_metric": map50_95_column,
            **summarize_row(best_map50_95_row),
        }
        if best_map50_95_row is not None and map50_95_column is not None
        else None
    )

    return {
        "epochs_recorded": len(rows),
        "available_metric_columns": metric_columns,
        "available_val_loss_columns": val_loss_columns,
        "final_epoch": final_epoch,
        "best_epoch_by_fitness": best_epoch_by_fitness,
        "best_epoch_by_map50_95": best_epoch_by_map50_95,
        "best_epoch": best_epoch_legacy,
    }


def validate_staging_destination(staging_dir: Path, overwrite: bool) -> None:
    """Ensure ``staging_dir`` is absent or a valid directory, guarding overwrites."""
    if not (staging_dir.exists() or staging_dir.is_symlink()):
        return
    if staging_dir.is_symlink() and not staging_dir.exists():
        raise NotADirectoryError(
            f"Artifact staging destination is a broken symlink: {staging_dir}."
        )
    if not staging_dir.is_dir():
        raise NotADirectoryError(
            f"Artifact staging destination is not a directory: {staging_dir}."
        )
    if not overwrite:
        raise FileExistsError(
            f"Artifact staging directory already exists: {staging_dir}. "
            "Re-run with --overwrite to replace it."
        )


def resolve_comparison_csv(
    experiment_id: str,
    comparison_csv: Path | None = None,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> Path | None:
    """Locate and validate the optional checkpoint comparison CSV if supplied or present."""
    # When explicitly passed, require the file to exist and be non-empty.
    if comparison_csv is not None:
        candidate = comparison_csv.expanduser()
        explicit = True
    else:
        # Otherwise check the standard results/<experiment_id>/checkpoint_comparison.csv path.
        candidate = results_root.expanduser() / experiment_id / COMPARISON_CSV_FILENAME
        explicit = False

    if candidate.is_symlink() and not candidate.exists():
        raise FileNotFoundError(f"Comparison CSV is a broken symlink: {candidate}.")

    if not candidate.exists():
        if explicit:
            raise FileNotFoundError(f"Specified comparison CSV does not exist: {candidate.resolve()}")
        # Missing optional file is allowed for older or fresh experiments.
        return None

    resolved = candidate.resolve()
    if not resolved.is_file():
        raise ValueError(f"Comparison CSV path is not a regular file: {resolved}.")
    if resolved.stat().st_size == 0:
        raise ValueError(f"Comparison CSV is empty (0 bytes): {resolved}.")
    return resolved


def collect_artifacts(
    experiment_id: str,
    run_dir: Path | None = None,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    overwrite: bool = False,
    comparison_csv: Path | None = None,
    results_root: Path = DEFAULT_RESULTS_ROOT,
) -> Path:
    """Validate, copy, hash, and stage artifacts for one YOLO training run."""
    validated_id = validate_experiment_id(experiment_id)
    resolved_output_root = output_root.expanduser().resolve()
    staging_dir = resolved_output_root / validated_id

    # Guard against invalid destinations and accidental overwrites before any work.
    validate_staging_destination(staging_dir, overwrite=overwrite)

    # Validate source directory, required files, config, and metrics before mutating output.
    resolved_run_dir = resolve_run_dir(
        experiment_id=validated_id,
        run_dir=run_dir,
        runs_root=runs_root,
    )
    source_files = validate_required_files(resolved_run_dir)
    # Check for an optional post-training checkpoint comparison CSV before touching staging.
    resolved_comparison_csv = resolve_comparison_csv(
        experiment_id=validated_id,
        comparison_csv=comparison_csv,
        results_root=results_root,
    )
    training_config = load_training_config(source_files["args.yaml"])
    validation_metrics = extract_validation_metrics(source_files["results.csv"])
    git_info = get_git_info(REPO_ROOT)

    resolved_output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{validated_id}.tmp-", dir=resolved_output_root)
    )
    backup_dir: Path | None = None

    try:
        checkpoints_meta: dict[str, dict[str, Any]] = {}
        artifacts_meta: dict[str, dict[str, Any]] = {}
        analysis_meta: dict[str, dict[str, Any]] = {}

        # Copy and verify the four required training files without touching originals.
        for filename, src_path in source_files.items():
            dst_path = temp_dir / filename
            source_sha256 = compute_sha256(src_path)
            shutil.copy2(src_path, dst_path)
            copied_sha256 = compute_sha256(dst_path)
            if copied_sha256 != source_sha256:
                raise RuntimeError(
                    f"Integrity check failed for '{filename}': copied file SHA-256 "
                    f"({copied_sha256}) does not match source SHA-256 ({source_sha256})."
                )
            entry = {
                "filename": filename,
                "source_relative_path": REQUIRED_FILES[filename].as_posix(),
                "size_bytes": dst_path.stat().st_size,
                "sha256": copied_sha256,
            }
            if filename in CHECKPOINT_FILES:
                checkpoints_meta[filename] = entry
            else:
                artifacts_meta[filename] = entry

        # Copy the optional comparison CSV into analysis/ so it stays separate from results.csv and checkpoints.
        if resolved_comparison_csv is not None:
            analysis_dst = temp_dir / STAGED_COMPARISON_CSV_REL_PATH
            analysis_dst.parent.mkdir(parents=True, exist_ok=True)
            analysis_source_sha256 = compute_sha256(resolved_comparison_csv)
            shutil.copy2(resolved_comparison_csv, analysis_dst)
            analysis_copied_sha256 = compute_sha256(analysis_dst)
            if analysis_copied_sha256 != analysis_source_sha256:
                raise RuntimeError(
                    f"Integrity check failed for '{COMPARISON_CSV_FILENAME}': copied file SHA-256 "
                    f"({analysis_copied_sha256}) does not match source SHA-256 ({analysis_source_sha256})."
                )
            analysis_meta[COMPARISON_CSV_FILENAME] = {
                "filename": COMPARISON_CSV_FILENAME,
                "source_relative_path": STAGED_COMPARISON_CSV_REL_PATH.as_posix(),
                "source_path": str(resolved_comparison_csv),
                "size_bytes": analysis_dst.stat().st_size,
                "sha256": analysis_copied_sha256,
            }

        metadata: dict[str, Any] = {
            "schema_version": METADATA_SCHEMA_VERSION,
            "experiment_id": validated_id,
            "collection_timestamp": datetime.now(timezone.utc).isoformat(),
            "source_run_dir": str(resolved_run_dir),
            "git_commit_hash": git_info["commit_hash"],
            "git_branch": git_info["branch"],
            "git_is_dirty": git_info["is_dirty"],
            "checkpoints": checkpoints_meta,
            "artifacts": artifacts_meta,
            "training_config": training_config,
            "validation_metrics": validation_metrics,
        }
        # Only add analysis_artifacts when present to stay backward compatible with older metadata.
        if analysis_meta:
            metadata["analysis_artifacts"] = analysis_meta

        metadata_path = temp_dir / "metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
            handle.write("\n")

        # Swap staged directory into place safely; restore backup if rename fails.
        validate_staging_destination(staging_dir, overwrite=overwrite)
        if staging_dir.exists() or staging_dir.is_symlink():
            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".{validated_id}.bak-", dir=resolved_output_root)
            )
            backup_dir.rmdir()
            staging_dir.rename(backup_dir)

        temp_dir.rename(staging_dir)

        if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
            if backup_dir.is_symlink():
                backup_dir.unlink()
            else:
                shutil.rmtree(backup_dir)
    except Exception:
        if (
            backup_dir is not None
            and (backup_dir.exists() or backup_dir.is_symlink())
            and not (staging_dir.exists() or staging_dir.is_symlink())
        ):
            backup_dir.rename(staging_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    return staging_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_id",
        help="Experiment identifier (e.g., experiment_01).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Explicit path to the YOLO training run directory.",
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help=f"Root directory searched during auto-discovery (default: {DEFAULT_RUNS_ROOT}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Base staging directory (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to checkpoint_comparison.csv "
            f"(default lookup: {DEFAULT_RESULTS_ROOT}/<experiment_id>/{COMPARISON_CSV_FILENAME})."
        ),
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=DEFAULT_RESULTS_ROOT,
        help=f"Base results directory checked for optional analysis files (default: {DEFAULT_RESULTS_ROOT}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing staged artifact directory for this experiment.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        staging_dir = collect_artifacts(
            experiment_id=args.experiment_id,
            run_dir=args.run_dir,
            runs_root=args.runs_root,
            output_root=args.output_root,
            overwrite=args.overwrite,
            comparison_csv=args.comparison_csv,
            results_root=args.results_root,
        )
    except (FileExistsError, FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        detail = exc.strerror or str(exc)
        if exc.filename:
            print(f"Error: Filesystem error for '{exc.filename}': {detail}", file=sys.stderr)
        else:
            print(f"Error: Filesystem error: {detail}", file=sys.stderr)
        return 1

    print(f"Artifacts collected successfully under: {staging_dir}")
    for name in (*REQUIRED_FILES.keys(), "metadata.json"):
        print(f"  - {staging_dir / name}")
    staged_comparison = staging_dir / STAGED_COMPARISON_CSV_REL_PATH
    if staged_comparison.is_file():
        print(f"  - {staged_comparison}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
