"""I EXPERIENCED MY FIRST DIVERGENT BRANCH😂😂😂, IMAGINE IT AS THIS:
A → B
 \
  C
 AND WE NEED TO FIX IT TO THIS:
 A → B → C'
 C' INSTEAD OF C BCS ITS HASH CHANGES.
 WHAT I DID TO FIX IT: 
1)git status
git rebase origin/experiments
Provided the working tree is clean, Git replays our local commit on top of the remote commit.
2)git log --oneline -5
git push origin experiments
Git creates a new commit with a different parent(B instead of A) and therefore a different hash(C is now C'). Its code changes are preserved.

Publish lightweight experiment records from staging into the GitHub repo.

Reads collected artifacts from:
    outputs/artifacts_staging/<experiment_id>/

Writes documentation and lightweight tracking files into:
    experiments/<experiment_id>/
        README.md
        metadata.json
        configs/args.yaml
        results/results.csv

Checkpoint binaries (best.pt, last.pt) are never copied into GitHub. They stay
in the staging directory so they can be uploaded separately to a private Kaggle
Dataset.
"""

from __future__ import annotations

import argparse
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


# Default folders relative to the working directory.
DEFAULT_STAGING_ROOT = Path("outputs/artifacts_staging")
DEFAULT_EXPERIMENTS_ROOT = Path("experiments")
REPO_ROOT = Path(__file__).resolve().parent.parent

# Read files in 1 MiB chunks so hashing never loads huge files into memory.
HASH_CHUNK_SIZE = 1024 * 1024

# Source files required in staging to build a complete published record.
REQUIRED_STAGING_FILES = ("results.csv", "args.yaml", "metadata.json")

# Map each lightweight source file to its destination inside experiments/<id>/.
PUBLISHED_FILE_MAP = {
    "results.csv": Path("results/results.csv"),
    "args.yaml": Path("configs/args.yaml"),
    "metadata.json": Path("metadata.json"),
}

# Optional checkpoint comparison CSV: staged under analysis/, published under results/.
COMPARISON_CSV_FILENAME = "checkpoint_comparison.csv"
STAGED_COMPARISON_CSV_REL_PATH = Path("analysis") / COMPARISON_CSV_FILENAME
PUBLISHED_COMPARISON_CSV_REL_PATH = Path("results") / COMPARISON_CSV_FILENAME

# Only allow safe single-name experiment IDs (no slashes or ".." traversal).
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Common YOLO config keys to show first in the README summary table.
SUMMARY_CONFIG_KEYS = (
    ("data", "Dataset config"),
    ("model", "Base model"),
    ("task", "Task"),
    ("epochs", "Epochs"),
    ("imgsz", "Image size"),
    ("batch", "Batch size"),
    ("patience", "Early-stopping patience"),
    ("optimizer", "Optimizer"),
    ("lr0", "Initial learning rate (`lr0`)"),
    ("lrf", "Final learning rate factor (`lrf`)"),
    ("device", "Device"),
    ("workers", "Data loader workers"),
    ("seed", "Random seed"),
    ("project", "Run project"),
    ("name", "Run name"),
)


def validate_experiment_id(experiment_id: str) -> str:
    """Check that the experiment ID is a safe single folder name."""
    # Strip outer spaces and reject empty names, dots, or path characters.
    cleaned = experiment_id.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("Experiment ID must be a non-empty name (e.g., experiment_01).")
    if not EXPERIMENT_ID_PATTERN.match(cleaned) or ".." in cleaned:
        raise ValueError(
            f"Invalid experiment ID '{experiment_id}'. Use only letters, digits, "
            "'.', '_', and '-', starting with a letter or digit (no path separators)."
        )
    return cleaned


def compute_sha256(file_path: Path) -> str:
    """Compute a file's SHA-256 fingerprint using chunked reads."""
    # Stream the file piece by piece and update the hash digest.
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_directory_destination(path: Path, overwrite: bool, label: str) -> None:
    """Check that a target folder is missing or a real folder (guard overwrites)."""
    # Nothing exists here yet, so creating a new folder is safe.
    if not (path.exists() or path.is_symlink()):
        return

    # Refuse broken symlinks so we do not fail halfway through publishing.
    if path.is_symlink() and not path.exists():
        raise NotADirectoryError(f"{label} is a broken symlink: {path}.")

    # Refuse regular files or symlinks pointing to files.
    if not path.is_dir():
        raise NotADirectoryError(f"{label} is not a directory: {path}.")

    # Block accidental replacement unless the user explicitly passed --overwrite.
    if not overwrite:
        raise FileExistsError(
            f"{label} already exists: {path}. "
            "Re-run with --overwrite to replace it."
        )


def validate_staging_dir(staging_dir: Path) -> dict[str, Path]:
    """Confirm the staging folder exists and holds all required lightweight files."""
    # Make sure the staging path itself is a real, accessible directory.
    if staging_dir.is_symlink() and not staging_dir.exists():
        raise NotADirectoryError(
            f"Staging directory is a broken symlink: {staging_dir}."
        )
    if not staging_dir.exists():
        raise FileNotFoundError(
            f"Staging directory does not exist: {staging_dir}. "
            "Run scripts/collect_artifacts.py first."
        )
    if not staging_dir.is_dir():
        raise NotADirectoryError(f"Staging path is not a directory: {staging_dir}.")

    # Check that each required file exists and is not empty (0 bytes).
    resolved_files: dict[str, Path] = {}
    missing_files: list[Path] = []
    empty_files: list[Path] = []
    for filename in REQUIRED_STAGING_FILES:
        file_path = staging_dir / filename
        if not file_path.is_file():
            missing_files.append(file_path)
            continue
        if file_path.stat().st_size == 0:
            empty_files.append(file_path)
            continue
        resolved_files[filename] = file_path

    # Collect all problems together so the user sees everything missing at once.
    errors: list[str] = []
    if missing_files:
        errors.append(
            "Missing required staging file(s): "
            + ", ".join(str(path) for path in missing_files)
        )
    if empty_files:
        errors.append(
            "Empty (0-byte) required staging file(s): "
            + ", ".join(str(path) for path in empty_files)
        )
    if errors:
        raise FileNotFoundError(
            f"Staging directory '{staging_dir}' is incomplete:\n"
            + "\n".join(f"  - {err}" for err in errors)
        )

    return resolved_files


def load_metadata(metadata_path: Path, expected_experiment_id: str) -> dict[str, Any]:
    """Load metadata.json and verify it is a valid object for this experiment."""
    # Parse JSON and reject corrupted or non-object metadata files.
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse '{metadata_path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(
            f"Expected a JSON object in '{metadata_path}', got {type(metadata).__name__}."
        )

    # Guard against accidentally publishing one experiment under another ID.
    recorded_id = metadata.get("experiment_id")
    if recorded_id is not None and recorded_id != expected_experiment_id:
        raise ValueError(
            f"Metadata experiment_id mismatch in '{metadata_path}': "
            f"expected '{expected_experiment_id}', found '{recorded_id}'."
        )

    return metadata


def verify_staged_artifact_hashes(
    source_files: dict[str, Path],
    metadata: dict[str, Any],
) -> None:
    """Compare staged results.csv and args.yaml hashes against metadata.json."""
    # Check only files that have a recorded SHA-256 hash inside metadata.json.
    artifacts_meta = metadata.get("artifacts")
    if not isinstance(artifacts_meta, dict):
        return

    for filename in ("results.csv", "args.yaml"):
        entry = artifacts_meta.get(filename)
        if not isinstance(entry, dict):
            continue
        expected_sha256 = entry.get("sha256")
        if not isinstance(expected_sha256, str) or not expected_sha256:
            continue
        actual_sha256 = compute_sha256(source_files[filename])
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"Staged file integrity check failed for '{filename}': "
                f"actual SHA-256 ({actual_sha256}) does not match "
                f"metadata.json SHA-256 ({expected_sha256})."
            )


def resolve_and_verify_comparison_csv(
    staging_dir: Path,
    metadata: dict[str, Any],
    comparison_csv: Path | None = None,
) -> Path | None:
    """Locate the optional comparison CSV and verify its SHA-256 when using staging."""
    analysis_meta = metadata.get("analysis_artifacts")
    recorded_entry = (
        analysis_meta.get(COMPARISON_CSV_FILENAME)
        if isinstance(analysis_meta, dict)
        else None
    )

    if comparison_csv is not None:
        # Explicit --comparison-csv path must exist and be non-empty.
        candidate = comparison_csv.expanduser()
        if candidate.is_symlink() and not candidate.exists():
            raise FileNotFoundError(f"Comparison CSV is a broken symlink: {candidate}.")
        if not candidate.exists():
            raise FileNotFoundError(f"Specified comparison CSV does not exist: {candidate.resolve()}")
        resolved = candidate.resolve()
        if not resolved.is_file():
            raise ValueError(f"Comparison CSV path is not a regular file: {resolved}.")
        if resolved.stat().st_size == 0:
            raise ValueError(f"Comparison CSV is empty (0 bytes): {resolved}.")
        return resolved

    # Otherwise check the staged analysis/checkpoint_comparison.csv file.
    staged_candidate = staging_dir / STAGED_COMPARISON_CSV_REL_PATH
    if staged_candidate.is_symlink() and not staged_candidate.exists():
        raise FileNotFoundError(f"Staged comparison CSV is a broken symlink: {staged_candidate}.")

    if not staged_candidate.exists():
        # Fail clearly if metadata advertises a comparison CSV that is missing from staging.
        if isinstance(recorded_entry, dict):
            raise FileNotFoundError(
                f"Metadata lists '{COMPARISON_CSV_FILENAME}' but file is missing: {staged_candidate}."
            )
        return None

    resolved = staged_candidate.resolve()
    if not resolved.is_file():
        raise ValueError(f"Staged comparison CSV is not a regular file: {resolved}.")
    if resolved.stat().st_size == 0:
        raise ValueError(f"Staged comparison CSV is empty (0 bytes): {resolved}.")

    # Verify the staged comparison CSV hash against metadata.json when recorded.
    if isinstance(recorded_entry, dict):
        expected_sha256 = recorded_entry.get("sha256")
        if isinstance(expected_sha256, str) and expected_sha256.strip():
            actual_sha256 = compute_sha256(resolved)
            if actual_sha256 != expected_sha256.strip():
                raise RuntimeError(
                    f"Staged file integrity check failed for '{COMPARISON_CSV_FILENAME}': "
                    f"actual SHA-256 ({actual_sha256}) does not match "
                    f"metadata.json SHA-256 ({expected_sha256.strip()})."
                )
    return resolved


def _escape_cell(value: Any) -> str:
    """Format a value safely for a single Markdown table cell."""
    # Replace newlines and pipe symbols so they do not break table columns.
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("|", r"\|")
    return text


def _format_value(value: Any) -> str:
    """Format numbers, booleans, lists, and missing values clearly for Markdown."""
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "Not available"
        return f"{value:.5f}"
    if isinstance(value, (list, dict)):
        return f"`{_escape_cell(json.dumps(value))}`"
    text = str(value).strip()
    return _escape_cell(text) if text else "Not available"


def _format_size(size_bytes: Any) -> str:
    """Convert a byte count into a readable string alongside the exact bytes."""
    if not isinstance(size_bytes, (int, float)) or isinstance(size_bytes, bool):
        return "Not available"
    if size_bytes < 0 or not math.isfinite(size_bytes):
        return "Not available"
    size_int = int(size_bytes)
    if size_int < 1024:
        return f"{size_int} B"
    if size_int < 1024 * 1024:
        return f"{size_int / 1024:.1f} KiB ({size_int:,} B)"
    return f"{size_int / (1024 * 1024):.2f} MiB ({size_int:,} B)"


def _render_metric_table(entry: dict[str, Any]) -> list[str]:
    """Render validation metrics and validation losses for one epoch entry."""
    lines: list[str] = []
    metrics = entry.get("metrics")
    val_losses = entry.get("val_losses")

    # Build one table combining any available metrics and validation losses.
    rows: list[tuple[str, str]] = []
    if isinstance(metrics, dict):
        for col, val in metrics.items():
            rows.append((f"`{_escape_cell(col)}`", _format_value(val)))
    if isinstance(val_losses, dict):
        for col, val in val_losses.items():
            rows.append((f"`{_escape_cell(col)}`", _format_value(val)))

    if not rows:
        lines.append("Not available.")
        return lines

    lines.append("| Metric | Value |")
    lines.append("|---|---:|")
    for name, value in rows:
        lines.append(f"| {name} | {value} |")
    return lines


def _render_epoch_section(title: str, entry: Any, show_fitness: bool = False) -> list[str]:
    """Render a clearly labeled README subsection for a selected best epoch."""
    lines = [f"### {title}", ""]
    if not isinstance(entry, dict):
        lines.append("Not available.")
        lines.append("")
        return lines

    # List the selection metadata so readers know how this epoch was chosen.
    lines.append(f"- **Epoch:** {_format_value(entry.get('epoch'))}")
    criterion = entry.get("selection_criterion")
    if criterion is not None:
        lines.append(f"- **Selection criterion:** `{_escape_cell(criterion)}`")
    metric_name = entry.get("selection_metric")
    if metric_name is not None:
        lines.append(f"- **Selection metric:** `{_escape_cell(metric_name)}`")

    if show_fitness:
        formula = entry.get("fitness_formula")
        if formula is not None:
            lines.append(f"- **Fitness formula:** `{_escape_cell(formula)}`")
        source_columns = entry.get("source_columns")
        if isinstance(source_columns, dict):
            map50_col = source_columns.get("map50")
            map50_95_col = source_columns.get("map50_95")
            if map50_col and map50_95_col:
                lines.append(
                    f"- **Source columns:** `{_escape_cell(map50_col)}`, "
                    f"`{_escape_cell(map50_95_col)}`"
                )
        lines.append(f"- **Fitness score:** {_format_value(entry.get('fitness'))}")

    lines.append("")
    lines.extend(_render_metric_table(entry))
    lines.append("")
    return lines


def render_experiment_readme(
    experiment_id: str,
    metadata: dict[str, Any],
    description: str | None = None,
) -> str:
    """Build a README.md report strictly from recorded metadata and results."""
    # Start with basic identity, objective, and provenance fields.
    lines = [
        f"# {experiment_id}",
        "",
        "## Overview",
        "",
        f"- **Experiment ID:** `{_escape_cell(experiment_id)}`",
        f"- **Objective / Description:** {_escape_cell(description.strip()) if description and description.strip() else 'Not provided.'}",
        f"- **Collection timestamp (UTC):** {_format_value(metadata.get('collection_timestamp'))}",
        f"- **Metadata schema version:** {_format_value(metadata.get('schema_version'))}",
        f"- **Source run directory:** `{_escape_cell(metadata.get('source_run_dir'))}`"
        if metadata.get("source_run_dir")
        else "- **Source run directory:** Not available",
        f"- **Git commit:** `{_escape_cell(metadata.get('git_commit_hash'))}`"
        if metadata.get("git_commit_hash")
        else "- **Git commit:** Not available",
        f"- **Git branch:** `{_escape_cell(metadata.get('git_branch'))}`"
        if metadata.get("git_branch")
        else "- **Git branch:** Not available",
        f"- **Working tree dirty at collection:** {_format_value(metadata.get('git_is_dirty'))}",
        "",
    ]

    # Show training and dataset parameters pulled directly from args.yaml metadata.
    lines.extend(["## Dataset and Training Configuration", ""])
    training_config = metadata.get("training_config")
    if isinstance(training_config, dict) and training_config:
        lines.append("| Parameter | Value |")
        lines.append("|---|---|")
        shown_keys: set[str] = set()
        for key, label in SUMMARY_CONFIG_KEYS:
            if key in training_config:
                shown_keys.add(key)
                lines.append(f"| {label} | {_format_value(training_config[key])} |")
        # Report count of additional keys without dumping hundreds of YOLO defaults.
        remaining_count = len(set(training_config.keys()) - shown_keys)
        lines.append("")
        lines.append(
            f"Full training configuration ({len(training_config)} total parameters, "
            f"{remaining_count} additional): [configs/args.yaml](configs/args.yaml)."
        )
    else:
        lines.append(
            "Training configuration summary is not available in `metadata.json`. "
            "See [configs/args.yaml](configs/args.yaml)."
        )
    lines.append("")

    # Show overall validation summary from the final recorded epoch.
    lines.extend(["## Validation Metrics", ""])
    val_metrics = metadata.get("validation_metrics")
    if isinstance(val_metrics, dict):
        lines.append(
            f"- **Epochs recorded:** {_format_value(val_metrics.get('epochs_recorded'))}"
        )
        lines.append("")
        final_epoch = val_metrics.get("final_epoch")
        lines.append("### Final Recorded Epoch")
        lines.append("")
        if isinstance(final_epoch, dict):
            lines.append(f"- **Epoch:** {_format_value(final_epoch.get('epoch'))}")
            lines.append("")
            lines.extend(_render_metric_table(final_epoch))
        else:
            lines.append("Not available.")
        lines.append("")

        # Show both best-epoch criteria distinctly (never conflating them).
        lines.append("## Best Epoch Selection")
        lines.append("")
        has_new_fields = (
            "best_epoch_by_fitness" in val_metrics
            or "best_epoch_by_map50_95" in val_metrics
        )
        if has_new_fields:
            lines.extend(
                _render_epoch_section(
                    "Best Epoch by Ultralytics Fitness",
                    val_metrics.get("best_epoch_by_fitness"),
                    show_fitness=True,
                )
            )
            lines.extend(
                _render_epoch_section(
                    "Best Epoch by mAP50-95",
                    val_metrics.get("best_epoch_by_map50_95"),
                    show_fitness=False,
                )
            )
        else:
            # Support older metadata files that only recorded the legacy best_epoch field.
            lines.extend(
                _render_epoch_section(
                    "Best Epoch (Legacy Field)",
                    val_metrics.get("best_epoch"),
                    show_fitness=False,
                )
            )
    else:
        lines.append("Validation metrics are not available in `metadata.json`.")
        lines.append("")
        lines.extend(["## Best Epoch Selection", "", "Not available.", ""])

    # Document published lightweight files and external checkpoint hashes separately.
    lines.extend(["## Artifacts", "", "### Published in Repository", ""])
    lines.append("| File | Description | Size | SHA-256 |")
    lines.append("|---|---|---|---|")
    artifacts_meta = metadata.get("artifacts") if isinstance(metadata.get("artifacts"), dict) else {}
    published_rows = (
        ("README.md", "README.md", "Generated experiment summary", None),
        ("results/results.csv", "results/results.csv", "Per-epoch training and validation metrics", artifacts_meta.get("results.csv")),
        ("configs/args.yaml", "configs/args.yaml", "Full Ultralytics training configuration", artifacts_meta.get("args.yaml")),
        ("metadata.json", "metadata.json", "Structured experiment metadata and hashes", None),
    )
    for display_name, link_target, purpose, meta_entry in published_rows:
        if isinstance(meta_entry, dict):
            size_text = _format_size(meta_entry.get("size_bytes"))
            sha_value = meta_entry.get("sha256")
            sha_text = f"`{_escape_cell(sha_value)}`" if sha_value else "Not available"
        else:
            size_text = "Generated"
            sha_text = "Not tracked in source metadata"
        lines.append(
            f"| [{display_name}]({link_target}) | {purpose} | {size_text} | {sha_text} |"
        )
    lines.append("")

    # List checkpoint binaries by metadata hash only; never copy them into Git.
    lines.extend(["### Model Checkpoints (External — Not Stored in Git)", ""])
    lines.append(
        "Checkpoint binaries (`best.pt`, `last.pt`) are excluded from GitHub via `.gitignore` "
        f"and remain in `outputs/artifacts_staging/{experiment_id}/` for upload to the "
        "private Kaggle Dataset."
    )
    lines.append("")
    checkpoints_meta = metadata.get("checkpoints")
    if isinstance(checkpoints_meta, dict) and checkpoints_meta:
        lines.append("| Checkpoint | Source Path | Size | SHA-256 |")
        lines.append("|---|---|---|---|")
        for filename in sorted(checkpoints_meta.keys()):
            entry = checkpoints_meta[filename]
            if not isinstance(entry, dict):
                lines.append(f"| `{_escape_cell(filename)}` | Not available | Not available | Not available |")
                continue
            rel_path = entry.get("source_relative_path")
            rel_text = f"`{_escape_cell(rel_path)}`" if rel_path else "Not available"
            size_text = _format_size(entry.get("size_bytes"))
            sha_val = entry.get("sha256")
            sha_text = f"`{_escape_cell(sha_val)}`" if sha_val else "Not available"
            lines.append(f"| `{_escape_cell(filename)}` | {rel_text} | {size_text} | {sha_text} |")
    else:
        lines.append("Checkpoint metadata is not available.")
    lines.append("")

    # Show optional post-training analysis artifacts without inventing or interpreting metrics.
    analysis_meta = metadata.get("analysis_artifacts")
    comparison_entry = (
        analysis_meta.get(COMPARISON_CSV_FILENAME)
        if isinstance(analysis_meta, dict)
        else None
    )
    if isinstance(comparison_entry, dict):
        published_rel = (
            comparison_entry.get("published_relative_path")
            or PUBLISHED_COMPARISON_CSV_REL_PATH.as_posix()
        )
        comp_size = _format_size(comparison_entry.get("size_bytes"))
        comp_sha = comparison_entry.get("sha256")
        comp_sha_text = f"`{_escape_cell(comp_sha)}`" if comp_sha else "Not available"
        lines.extend(
            [
                "### Analysis Artifacts",
                "",
                "A checkpoint comparison between `best.pt` and `last.pt` was performed "
                "and included below. The original YOLO training `results/results.csv` "
                "is unchanged.",
                "",
                "| File | Description | Size | SHA-256 |",
                "|---|---|---|---|",
                f"| [{published_rel}]({published_rel}) | Checkpoint comparison (`best.pt` vs `last.pt`) | {comp_size} | {comp_sha_text} |",
                "",
            ]
        )

    # Add a clear placeholder reminder so no conclusions are ever fabricated.
    lines.extend(
        [
            "## Notes",
            "",
            "This file was generated automatically from `metadata.json`. "
            "No experimental conclusions or dataset findings have been inferred.",
            "",
        ]
    )
    return "\n".join(lines)


def _copy_verified_file(src_path: Path, dst_path: Path) -> None:
    """Copy a file and confirm its SHA-256 digest matches the source."""
    # Ensure the destination subfolder (configs/ or results/) exists first.
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = compute_sha256(src_path)
    shutil.copy2(src_path, dst_path)
    copied_sha256 = compute_sha256(dst_path)
    if copied_sha256 != source_sha256:
        raise RuntimeError(
            f"Integrity check failed for '{src_path.name}': copied SHA-256 "
            f"({copied_sha256}) does not match source SHA-256 ({source_sha256})."
        )


def publish_experiment(
    experiment_id: str,
    description: str | None = None,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    experiments_root: Path = DEFAULT_EXPERIMENTS_ROOT,
    overwrite: bool = False,
    comparison_csv: Path | None = None,
) -> tuple[Path, list[Path]]:
    """Validate staged artifacts and publish lightweight files into experiments/<id>/."""
    # Step 1: Validate experiment ID and destination before touching any files.
    validated_id = validate_experiment_id(experiment_id)
    resolved_staging_dir = staging_root.expanduser().resolve() / validated_id
    resolved_experiments_root = experiments_root.expanduser().resolve()
    dest_dir = resolved_experiments_root / validated_id

    validate_directory_destination(
        dest_dir,
        overwrite=overwrite,
        label="Published experiment directory",
    )

    # Step 2: Validate all required staging files, metadata, and optional comparison CSV.
    source_files = validate_staging_dir(resolved_staging_dir)
    metadata = load_metadata(source_files["metadata.json"], expected_experiment_id=validated_id)
    verify_staged_artifact_hashes(source_files, metadata)
    resolved_comparison_csv = resolve_and_verify_comparison_csv(
        staging_dir=resolved_staging_dir,
        metadata=metadata,
        comparison_csv=comparison_csv,
    )

    # Work on a copy of metadata so the original staging metadata.json is never modified.
    published_metadata = dict(metadata)
    if resolved_comparison_csv is not None:
        comp_sha256 = compute_sha256(resolved_comparison_csv)
        comp_size = resolved_comparison_csv.stat().st_size
        existing_analysis = (
            dict(metadata["analysis_artifacts"])
            if isinstance(metadata.get("analysis_artifacts"), dict)
            else {}
        )
        prior_entry = (
            dict(existing_analysis[COMPARISON_CSV_FILENAME])
            if isinstance(existing_analysis.get(COMPARISON_CSV_FILENAME), dict)
            else {}
        )
        prior_entry.update(
            {
                "filename": COMPARISON_CSV_FILENAME,
                "published_relative_path": PUBLISHED_COMPARISON_CSV_REL_PATH.as_posix(),
                "size_bytes": comp_size,
                "sha256": comp_sha256,
            }
        )
        # Record the actual source location accurately instead of assuming staging/analysis/.
        staged_comparison_path = (resolved_staging_dir / STAGED_COMPARISON_CSV_REL_PATH).resolve()
        if comparison_csv is not None and resolved_comparison_csv != staged_comparison_path:
            # Remove any stale staging-relative path copied from prior metadata.
            prior_entry.pop("source_relative_path", None)
            prior_entry["source_path"] = str(resolved_comparison_csv)
        else:
            prior_entry.setdefault("source_relative_path", STAGED_COMPARISON_CSV_REL_PATH.as_posix())
        existing_analysis[COMPARISON_CSV_FILENAME] = prior_entry
        published_metadata["analysis_artifacts"] = existing_analysis

    readme_text = render_experiment_readme(
        experiment_id=validated_id,
        metadata=published_metadata,
        description=description,
    )

    # Step 3: Build the published folder inside a temporary sibling directory first.
    resolved_experiments_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{validated_id}.tmp-", dir=resolved_experiments_root)
    )
    backup_dir: Path | None = None

    try:
        # Copy the required lightweight files into temp_dir without modifying staging.
        for src_name, rel_dest in PUBLISHED_FILE_MAP.items():
            # Write updated metadata JSON when a comparison CSV was attached; otherwise copy byte-for-byte.
            if src_name == "metadata.json" and resolved_comparison_csv is not None:
                metadata_out = temp_dir / rel_dest
                metadata_out.parent.mkdir(parents=True, exist_ok=True)
                with metadata_out.open("w", encoding="utf-8") as handle:
                    json.dump(published_metadata, handle, indent=2)
                    handle.write("\n")
                continue
            _copy_verified_file(source_files[src_name], temp_dir / rel_dest)

        # Copy the optional checkpoint comparison CSV into results/checkpoint_comparison.csv.
        if resolved_comparison_csv is not None:
            _copy_verified_file(
                resolved_comparison_csv,
                temp_dir / PUBLISHED_COMPARISON_CSV_REL_PATH,
            )

        readme_path = temp_dir / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")

        # Safety check: guarantee no checkpoint binaries ended up in the publish folder.
        checkpoint_leaks = sorted(temp_dir.rglob("*.pt"))
        if checkpoint_leaks:
            raise RuntimeError(
                "Refusing to publish checkpoint file(s): "
                + ", ".join(str(path) for path in checkpoint_leaks)
            )

        # Step 4: Swap the temp folder into place; restore backup if anything fails.
        validate_directory_destination(
            dest_dir,
            overwrite=overwrite,
            label="Published experiment directory",
        )
        if dest_dir.exists() or dest_dir.is_symlink():
            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".{validated_id}.bak-", dir=resolved_experiments_root)
            )
            backup_dir.rmdir()
            dest_dir.rename(backup_dir)

        temp_dir.rename(dest_dir)

        # Remove the replaced backup only after the new directory is safely in place.
        if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
            if backup_dir.is_symlink():
                backup_dir.unlink()
            else:
                shutil.rmtree(backup_dir)
    except Exception:
        # Roll back the previous published folder if the swap did not complete.
        if (
            backup_dir is not None
            and (backup_dir.exists() or backup_dir.is_symlink())
            and not (dest_dir.exists() or dest_dir.is_symlink())
        ):
            backup_dir.rename(dest_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    created_files = [
        dest_dir / "README.md",
        *(dest_dir / rel_dest for rel_dest in PUBLISHED_FILE_MAP.values()),
    ]
    if resolved_comparison_csv is not None:
        created_files.append(dest_dir / PUBLISHED_COMPARISON_CSV_REL_PATH)
    return dest_dir, sorted(created_files)


def get_git_status_summary(repo_root: Path) -> str | None:
    """Return read-only ``git status --short`` output, or None if unavailable."""
    # Never commit or push; only display status for the user to review.
    try:
        completed = subprocess.run(
            ["git", "status", "--short"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.rstrip()


def parse_args() -> argparse.Namespace:
    """Parse command-line options for publishing an experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_id",
        help="Experiment identifier to publish (e.g., experiment_01).",
    )
    parser.add_argument(
        "--description",
        type=str,
        default=None,
        help="Optional experiment objective or short description for README.md.",
    )
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=DEFAULT_STAGING_ROOT,
        help=f"Base staging directory containing collected artifacts (default: {DEFAULT_STAGING_ROOT}).",
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=DEFAULT_EXPERIMENTS_ROOT,
        help=f"Destination root for published experiment records (default: {DEFAULT_EXPERIMENTS_ROOT}).",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to checkpoint_comparison.csv "
            f"(default lookup: <staging_dir>/{STAGED_COMPARISON_CSV_REL_PATH.as_posix()})."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing published experiment directory.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the experiment publisher CLI and print results or concise errors."""
    args = parse_args()
    try:
        dest_dir, created_files = publish_experiment(
            experiment_id=args.experiment_id,
            description=args.description,
            staging_root=args.staging_root,
            experiments_root=args.experiments_root,
            overwrite=args.overwrite,
            comparison_csv=args.comparison_csv,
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

    # Display what was published so the user can inspect before committing.
    print(f"Experiment published successfully under: {dest_dir}")
    print("Files created:")
    for file_path in created_files:
        print(f"  - {file_path}")

    # Show current Git status without modifying the repository history.
    git_status = get_git_status_summary(REPO_ROOT)
    print("\nGit status:")
    if git_status is None:
        print("  (git status unavailable)")
    elif not git_status:
        print("  (clean)")
    else:
        print(git_status)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
