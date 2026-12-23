"""Upload collected YOLO experiment artifacts to the private Kaggle Dataset.

This is Step 3 of the EdgeNav experiment artifact persistence workflow. It reads
one experiment's collected files from:

    outputs/artifacts_staging/<experiment_id>/

merges them into a copy of the existing Kaggle Dataset snapshot under:

    outputs/kaggle_upload/prepared/

and uploads a new dataset version to:

    sankethmadane/edgenav-experiment-artifacts

Each experiment is stored in its own folder inside the dataset:

    <experiment_id>/
        best.pt
        last.pt
        results.csv
        args.yaml
        metadata.json

The original staging directory and source snapshot are never modified.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any


# Target private Kaggle Dataset that stores all EdgeNav experiment artifacts.
DATASET_SLUG = "sankethmadane/edgenav-experiment-artifacts"
DATASET_TITLE = "EdgeNav Experiment Artifacts"
DATASET_METADATA_FILENAME = "dataset-metadata.json"

# Label stored inside Kaggle Notebook Secrets (Add-ons -> Secrets).
KAGGLE_SECRET_LABEL = "KAGGLE_API_TOKEN_Experiments_Automatic_exp_workflow"

# Environment variable name that the official Kaggle CLI expects.
KAGGLE_API_TOKEN_ENV_VAR = "KAGGLE_API_TOKEN"

# Default local folders (both live under outputs/, which is already gitignored).
DEFAULT_STAGING_ROOT = Path("outputs/artifacts_staging")
DEFAULT_UPLOAD_ROOT = Path("outputs/kaggle_upload")
PREPARED_DIR_NAME = "prepared"

# Common read-only mount locations used when a dataset is attached in Kaggle Notebooks.
DEFAULT_KAGGLE_INPUT_CANDIDATES = (
    Path("/kaggle/input/edgenav-experiment-artifacts"),
    Path("/kaggle/input/datasets/sankethmadane/edgenav-experiment-artifacts"),
)

# Exact five files expected inside outputs/artifacts_staging/<experiment_id>/.
REQUIRED_EXPERIMENT_FILES = (
    "best.pt",
    "last.pt",
    "results.csv",
    "args.yaml",
    "metadata.json",
)

# Optional post-training comparison CSV stored separately from model checkpoints.
COMPARISON_CSV_FILENAME = "checkpoint_comparison.csv"
ANALYSIS_SUBDIR_NAME = "analysis"
ANALYSIS_COMPARISON_CSV_REL_PATH = Path(ANALYSIS_SUBDIR_NAME) / COMPARISON_CSV_FILENAME

# File names that look like secrets and must never be uploaded.
FORBIDDEN_CREDENTIAL_FILENAMES = frozenset({"kaggle.json", ".env", "access_token"})

# Read files in 1 MiB chunks so hashing large .pt checkpoints uses little memory.
HASH_CHUNK_SIZE = 1024 * 1024

# Allow only safe single folder names (no slashes or ".." path traversal).
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_experiment_id(experiment_id: str) -> str:
    """Make sure the experiment ID is a safe single folder name."""
    # Trim outer whitespace and reject empty values, dots, or path separators.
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
    """Calculate a file's SHA-256 fingerprint using chunked reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def format_size(size_bytes: int) -> str:
    """Format a byte count into a human-readable size string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB ({size_bytes:,} B)"
    return f"{size_bytes / (1024 * 1024):.2f} MiB ({size_bytes:,} B)"


def _copy_verified_file(src_path: Path, dst_path: Path) -> int:
    """Copy one file and verify the copy matches the original SHA-256 hash."""
    # Create parent folders if they do not exist yet.
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    source_sha256 = compute_sha256(src_path)
    shutil.copy2(src_path, dst_path)
    copied_sha256 = compute_sha256(dst_path)
    if copied_sha256 != source_sha256:
        raise RuntimeError(
            f"Integrity check failed for '{src_path.name}': copied SHA-256 "
            f"({copied_sha256}) does not match source SHA-256 ({source_sha256})."
        )
    return dst_path.stat().st_size


def _is_path_inside(child: Path, parent: Path) -> bool:
    """Return True if ``child`` is located strictly inside ``parent``."""
    try:
        child.relative_to(parent)
        return child != parent
    except ValueError:
        return False


def _ensure_not_credential_file(path: Path) -> None:
    """Raise an error if a file name matches known Kaggle/secret credential files."""
    if path.name.lower() in FORBIDDEN_CREDENTIAL_FILENAMES:
        raise RuntimeError(
            f"Refusing to include potential credential file in upload: '{path}'."
        )


def validate_staging_dir(staging_dir: Path) -> dict[str, Path]:
    """Confirm the staging folder exists and contains all five required non-empty files."""
    # Reject broken symlinks, missing folders, or non-directories right away.
    if staging_dir.is_symlink() and not staging_dir.exists():
        raise NotADirectoryError(f"Staging directory is a broken symlink: {staging_dir}.")
    if not staging_dir.exists():
        raise FileNotFoundError(
            f"Staging directory does not exist: {staging_dir}. "
            "Run scripts/collect_artifacts.py first."
        )
    if not staging_dir.is_dir():
        raise NotADirectoryError(f"Staging path is not a directory: {staging_dir}.")

    # Check every required file exists, is a regular file, and is not empty.
    resolved_files: dict[str, Path] = {}
    missing_files: list[Path] = []
    empty_files: list[Path] = []
    for filename in REQUIRED_EXPERIMENT_FILES:
        file_path = staging_dir / filename
        if not file_path.is_file():
            missing_files.append(file_path)
            continue
        if file_path.stat().st_size == 0:
            empty_files.append(file_path)
            continue
        resolved_files[filename] = file_path

    # Report all missing or empty files together in one clear message.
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


def load_experiment_metadata(metadata_path: Path, expected_experiment_id: str) -> dict[str, Any]:
    """Parse metadata.json and confirm it belongs to the requested experiment."""
    # Load JSON and reject corrupted or non-dictionary files.
    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse '{metadata_path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(
            f"Expected a JSON object in '{metadata_path}', got {type(metadata).__name__}."
        )

    # Prevent uploading an experiment under the wrong folder name.
    recorded_id = metadata.get("experiment_id")
    if not isinstance(recorded_id, str) or not recorded_id.strip():
        raise ValueError(f"Missing or invalid 'experiment_id' in '{metadata_path}'.")
    if recorded_id != expected_experiment_id:
        raise ValueError(
            f"Metadata experiment_id mismatch in '{metadata_path}': "
            f"expected '{expected_experiment_id}', found '{recorded_id}'."
        )

    return metadata


def verify_staged_hashes(
    source_files: dict[str, Path],
    metadata: dict[str, Any],
) -> None:
    """Verify staged files against SHA-256 hashes wherever recorded in metadata.json."""
    # Collect expected hashes from both "checkpoints" and "artifacts" sections.
    expected_hashes: dict[str, str] = {}
    for section_name in ("checkpoints", "artifacts"):
        section = metadata.get(section_name)
        if not isinstance(section, dict):
            continue
        for filename, entry in section.items():
            if filename not in source_files or not isinstance(entry, dict):
                continue
            sha_value = entry.get("sha256")
            if isinstance(sha_value, str) and sha_value.strip():
                expected_hashes[filename] = sha_value.strip().lower()

    # Check each file that had a recorded hash; fail loudly on any mismatch.
    for filename, expected_sha256 in sorted(expected_hashes.items()):
        actual_sha256 = compute_sha256(source_files[filename]).lower()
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
    """Locate the optional comparison CSV and verify its SHA-256 against metadata.json."""
    analysis_meta = metadata.get("analysis_artifacts")
    recorded_entry = (
        analysis_meta.get(COMPARISON_CSV_FILENAME)
        if isinstance(analysis_meta, dict)
        else None
    )

    if comparison_csv is not None:
        # When passed explicitly, require the comparison CSV to exist and be non-empty.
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
    staged_candidate = staging_dir / ANALYSIS_COMPARISON_CSV_REL_PATH
    if staged_candidate.is_symlink() and not staged_candidate.exists():
        raise FileNotFoundError(f"Staged comparison CSV is a broken symlink: {staged_candidate}.")

    if not staged_candidate.exists():
        # Fail clearly if metadata lists the comparison CSV but the file is missing.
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
            actual_sha256 = compute_sha256(resolved).lower()
            expected_clean = expected_sha256.strip().lower()
            if actual_sha256 != expected_clean:
                raise RuntimeError(
                    f"Staged file integrity check failed for '{COMPARISON_CSV_FILENAME}': "
                    f"actual SHA-256 ({actual_sha256}) does not match "
                    f"metadata.json SHA-256 ({expected_clean})."
                )
    return resolved


def resolve_dataset_dir(
    dataset_dir: Path | None,
    kaggle_input_candidates: Sequence[Path] = DEFAULT_KAGGLE_INPUT_CANDIDATES,
) -> Path:
    """Locate and validate the existing Kaggle Dataset snapshot directory."""
    # When the user passes --dataset-dir, validate that exact path directly.
    if dataset_dir is not None:
        raw_path = dataset_dir.expanduser()
        if raw_path.is_symlink() and not raw_path.exists():
            raise NotADirectoryError(f"Dataset snapshot path is a broken symlink: {raw_path}.")
        resolved = raw_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(
                f"Dataset snapshot directory does not exist: {resolved}. "
                "Attach the existing Kaggle Dataset or pass a valid --dataset-dir."
            )
        if not resolved.is_dir():
            raise NotADirectoryError(f"Dataset snapshot path is not a directory: {resolved}.")
        return resolved

    # Otherwise check standard Kaggle Notebook read-only mount locations.
    found: dict[Path, Path] = {}
    for candidate in kaggle_input_candidates:
        if candidate.is_symlink() and not candidate.exists():
            continue
        if candidate.is_dir():
            resolved = candidate.resolve()
            found[resolved] = resolved

    matches = sorted(found.values())
    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        listing = "\n".join(f"  - {path}" for path in matches)
        raise RuntimeError(
            f"Multiple candidate dataset snapshot directories found:\n{listing}\n"
            "Re-run with --dataset-dir to select the exact base snapshot."
        )

    # Stop instead of silently creating an incomplete dataset version.
    searched = "\n".join(f"  - {path}" for path in kaggle_input_candidates)
    raise FileNotFoundError(
        f"Could not locate an existing snapshot of '{DATASET_SLUG}'.\n"
        f"Searched default Kaggle mount locations:\n{searched}\n"
        "Attach the dataset in your Kaggle Notebook or pass --dataset-dir <path> "
        "so earlier experiment folders are preserved."
    )


def build_dataset_metadata(snapshot_dir: Path) -> dict[str, Any]:
    """Load or build dataset-metadata.json targeting the existing EdgeNav dataset."""
    metadata_path = snapshot_dir / DATASET_METADATA_FILENAME
    if metadata_path.exists() or metadata_path.is_symlink():
        if not metadata_path.is_file():
            raise ValueError(f"Invalid '{DATASET_METADATA_FILENAME}' in snapshot: {metadata_path}.")
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                dataset_meta = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse '{metadata_path}': {exc}") from exc

        if not isinstance(dataset_meta, dict):
            raise ValueError(
                f"Expected a JSON object in '{metadata_path}', got {type(dataset_meta).__name__}."
            )

        # Make sure the snapshot metadata does not point at a different Kaggle Dataset.
        existing_id = dataset_meta.get("id")
        if existing_id is not None and existing_id != DATASET_SLUG:
            raise ValueError(
                f"Dataset metadata ID mismatch in '{metadata_path}': "
                f"expected '{DATASET_SLUG}', found '{existing_id}'."
            )
    else:
        # Kaggle Notebook mounts under /kaggle/input/ do not include dataset-metadata.json.
        dataset_meta = {}

    # Always pin the exact existing dataset ID while preserving other existing fields.
    result = dict(dataset_meta)
    result["id"] = DATASET_SLUG
    result.setdefault("title", DATASET_TITLE)
    result.setdefault("licenses", [{"name": "other"}])
    return result


def _copy_snapshot_contents(
    snapshot_dir: Path,
    temp_dir: Path,
    skip_experiment_id: str | None = None,
) -> list[str]:
    """Copy all existing dataset snapshot entries into temp_dir with SHA-256 checks."""
    preserved_entries: list[str] = []

    for entry in sorted(snapshot_dir.iterdir()):
        # Skip dataset-metadata.json because we write a validated copy separately.
        if entry.name == DATASET_METADATA_FILENAME:
            continue
        # When --overwrite is set, skip the old copy of the experiment being replaced.
        if skip_experiment_id is not None and entry.name == skip_experiment_id:
            continue

        # Refuse broken symlinks so nothing is silently lost.
        if entry.is_symlink() and not entry.exists():
            raise NotADirectoryError(f"Snapshot contains a broken symlink: {entry}.")

        if entry.is_dir():
            for src_file in sorted(entry.rglob("*")):
                if src_file.is_symlink() and not src_file.exists():
                    raise NotADirectoryError(f"Snapshot contains a broken symlink: {src_file}.")
                if src_file.is_dir():
                    continue
                _ensure_not_credential_file(src_file)
                rel_path = src_file.relative_to(snapshot_dir)
                _copy_verified_file(src_file, temp_dir / rel_path)
            # Keep empty directories as well if present in the base snapshot.
            target_dir = temp_dir / entry.name
            target_dir.mkdir(parents=True, exist_ok=True)
            preserved_entries.append(f"{entry.name}/")
        else:
            _ensure_not_credential_file(entry)
            _copy_verified_file(entry, temp_dir / entry.name)
            preserved_entries.append(entry.name)

    return preserved_entries


def prepare_upload_snapshot(
    experiment_id: str,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    dataset_dir: Path | None = None,
    upload_root: Path = DEFAULT_UPLOAD_ROOT,
    overwrite: bool = False,
    kaggle_input_candidates: Sequence[Path] = DEFAULT_KAGGLE_INPUT_CANDIDATES,
    comparison_csv: Path | None = None,
) -> dict[str, Any]:
    """Validate everything and assemble the complete dataset version directory."""
    # Step 1: Validate the experiment ID, staging directory, and base dataset snapshot.
    validated_id = validate_experiment_id(experiment_id)
    staging_dir = staging_root.expanduser().resolve() / validated_id
    resolved_upload_root = upload_root.expanduser().resolve()
    upload_dir = resolved_upload_root / PREPARED_DIR_NAME

    source_files = validate_staging_dir(staging_dir)
    metadata = load_experiment_metadata(source_files["metadata.json"], expected_experiment_id=validated_id)
    verify_staged_hashes(source_files, metadata)
    # Locate and verify optional checkpoint_comparison.csv (from --comparison-csv or staging/analysis/).
    resolved_comparison_csv = resolve_and_verify_comparison_csv(
        staging_dir=staging_dir,
        metadata=metadata,
        comparison_csv=comparison_csv,
    )

    resolved_snapshot_dir = resolve_dataset_dir(
        dataset_dir=dataset_dir,
        kaggle_input_candidates=kaggle_input_candidates,
    )

    # Prevent overlapping paths that could corrupt staging or recurse during copy/swap.
    if (
        upload_dir == staging_dir
        or _is_path_inside(upload_dir, staging_dir)
        or _is_path_inside(staging_dir, upload_dir)
    ):
        raise ValueError(
            f"Upload directory '{upload_dir}' must not overlap staging directory '{staging_dir}'."
        )
    if (
        _is_path_inside(upload_dir, resolved_snapshot_dir)
        or _is_path_inside(resolved_snapshot_dir, upload_dir)
    ):
        raise ValueError(
            f"Upload directory '{upload_dir}' must not be nested inside or contain "
            f"snapshot directory '{resolved_snapshot_dir}'."
        )

    # Refuse duplicate experiment uploads unless --overwrite was explicitly provided.
    existing_exp_in_snapshot = resolved_snapshot_dir / validated_id
    had_existing_experiment = (
        existing_exp_in_snapshot.exists() or existing_exp_in_snapshot.is_symlink()
    )
    if had_existing_experiment and not overwrite:
        raise FileExistsError(
            f"Experiment '{validated_id}' already exists in dataset snapshot "
            f"'{resolved_snapshot_dir}'. Re-run with --overwrite to replace it."
        )

    dataset_metadata = build_dataset_metadata(resolved_snapshot_dir)

    # Step 2: Check that the prepared upload path is safe before touching it.
    if upload_dir.is_symlink() and not upload_dir.exists():
        raise NotADirectoryError(f"Upload directory is a broken symlink: {upload_dir}.")
    if upload_dir.exists() and not upload_dir.is_dir():
        raise NotADirectoryError(f"Upload path exists and is not a directory: {upload_dir}.")

    # Step 3: Build the new version in a temporary sibling folder so failures stay safe.
    resolved_upload_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{validated_id}.upload-tmp-", dir=resolved_upload_root)
    )
    backup_dir: Path | None = None

    try:
        # Preserve all earlier experiments and other dataset files from the base snapshot.
        preserved_entries = _copy_snapshot_contents(
            snapshot_dir=resolved_snapshot_dir,
            temp_dir=temp_dir,
            skip_experiment_id=validated_id if overwrite else None,
        )

        # Copy the five intended core files (defer metadata.json when explicit --comparison-csv updates it).
        experiment_target_dir = temp_dir / validated_id
        experiment_target_dir.mkdir(parents=True, exist_ok=True)
        update_snapshot_metadata = resolved_comparison_csv is not None and comparison_csv is not None
        for filename in REQUIRED_EXPERIMENT_FILES:
            if filename == "metadata.json" and update_snapshot_metadata:
                continue
            _copy_verified_file(source_files[filename], experiment_target_dir / filename)

        # Keep optional checkpoint_comparison.csv separated inside <experiment_id>/analysis/.
        if resolved_comparison_csv is not None:
            comp_dst_path = experiment_target_dir / ANALYSIS_COMPARISON_CSV_REL_PATH
            comp_size = _copy_verified_file(resolved_comparison_csv, comp_dst_path)

            # Update only the snapshot copy of metadata.json so CSV and metadata hashes always match.
            if update_snapshot_metadata:
                comp_sha256 = compute_sha256(comp_dst_path)
                snapshot_metadata = dict(metadata)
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
                        "destination_relative_path": ANALYSIS_COMPARISON_CSV_REL_PATH.as_posix(),
                        "size_bytes": comp_size,
                        "sha256": comp_sha256,
                    }
                )
                # Record the actual source location accurately (do not mislabel external files as staged).
                staged_comparison_path = (staging_dir / ANALYSIS_COMPARISON_CSV_REL_PATH).resolve()
                if resolved_comparison_csv != staged_comparison_path:
                    prior_entry.pop("source_relative_path", None)
                    prior_entry["source_path"] = str(resolved_comparison_csv)
                else:
                    prior_entry.setdefault(
                        "source_relative_path",
                        ANALYSIS_COMPARISON_CSV_REL_PATH.as_posix(),
                    )
                existing_analysis[COMPARISON_CSV_FILENAME] = prior_entry
                snapshot_metadata["analysis_artifacts"] = existing_analysis

                snapshot_meta_path = experiment_target_dir / "metadata.json"
                with snapshot_meta_path.open("w", encoding="utf-8") as handle:
                    json.dump(snapshot_metadata, handle, indent=2)
                    handle.write("\n")

        # Write dataset-metadata.json pointing to the existing private dataset.
        dataset_meta_path = temp_dir / DATASET_METADATA_FILENAME
        with dataset_meta_path.open("w", encoding="utf-8") as handle:
            json.dump(dataset_metadata, handle, indent=2)
            handle.write("\n")

        # Final safety check: allow only the 5 core files plus optional analysis/checkpoint_comparison.csv.
        expected_top_level = set(REQUIRED_EXPERIMENT_FILES)
        if resolved_comparison_csv is not None:
            expected_top_level.add(ANALYSIS_SUBDIR_NAME)
        actual_exp_entries = {path.name for path in experiment_target_dir.iterdir()}
        if actual_exp_entries != expected_top_level:
            raise RuntimeError(
                f"Prepared experiment directory contains unexpected entries: {sorted(actual_exp_entries)}."
            )
        if resolved_comparison_csv is not None:
            analysis_dir = experiment_target_dir / ANALYSIS_SUBDIR_NAME
            actual_analysis_files = sorted(path.name for path in analysis_dir.iterdir())
            if actual_analysis_files != [COMPARISON_CSV_FILENAME]:
                raise RuntimeError(
                    f"Prepared analysis directory contains unexpected files: {actual_analysis_files}."
                )

        # Final safety check: ensure no credential files exist anywhere in the upload folder.
        all_files = sorted(path for path in temp_dir.rglob("*") if path.is_file())
        for file_path in all_files:
            _ensure_not_credential_file(file_path)

        included_files = [
            path.relative_to(temp_dir).as_posix() for path in all_files
        ]
        total_size_bytes = sum(path.stat().st_size for path in all_files)

        # Step 4: Swap temp_dir into upload_dir; keep the old snapshot if swapping fails.
        if upload_dir.exists() or upload_dir.is_symlink():
            backup_dir = Path(
                tempfile.mkdtemp(prefix=".prepared.bak-", dir=resolved_upload_root)
            )
            backup_dir.rmdir()
            upload_dir.rename(backup_dir)

        temp_dir.rename(upload_dir)

        # Remove the previous snapshot backup only after the swap succeeds.
        if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
            if backup_dir.is_symlink():
                backup_dir.unlink()
            else:
                shutil.rmtree(backup_dir)
    except Exception:
        # Restore the previous upload snapshot and clean up temporary files on any failure.
        if (
            backup_dir is not None
            and (backup_dir.exists() or backup_dir.is_symlink())
            and not (upload_dir.exists() or upload_dir.is_symlink())
        ):
            backup_dir.rename(upload_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise

    return {
        "experiment_id": validated_id,
        "dataset_slug": DATASET_SLUG,
        "staging_dir": staging_dir,
        "snapshot_dir": resolved_snapshot_dir,
        "upload_dir": upload_dir,
        "preserved_entries": preserved_entries,
        "included_files": included_files,
        "total_size_bytes": total_size_bytes,
        "replaced_existing": bool(overwrite and had_existing_experiment),
    }


def _get_kaggle_config_dir(env: Mapping[str, str]) -> Path:
    """Return the directory where the Kaggle CLI stores local auth files."""
    configured = env.get("KAGGLE_CONFIG_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".kaggle"


def _has_local_kaggle_auth(env: Mapping[str, str]) -> bool:
    """Check if local Kaggle CLI credentials are already configured."""
    # Check legacy username/key environment variables.
    if env.get("KAGGLE_USERNAME", "").strip() and env.get("KAGGLE_KEY", "").strip():
        return True

    # Check standard Kaggle CLI credential files in ~/.kaggle (or KAGGLE_CONFIG_DIR).
    config_dir = _get_kaggle_config_dir(env)
    for filename in ("access_token", "kaggle.json"):
        candidate = config_dir / filename
        if candidate.is_file() and candidate.stat().st_size > 0:
            return True
    return False


def _load_kaggle_secret_token() -> str | None:
    """Try reading the Kaggle API token from Kaggle Notebook Secrets if available."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]
    except ImportError:
        # Not running inside a Kaggle Notebook environment.
        return None

    try:
        # Read using the exact label configured in Kaggle Notebook Secrets.
        token = UserSecretsClient().get_secret(KAGGLE_SECRET_LABEL)
    except Exception:
        # Secret is missing or cannot be accessed in this notebook; caller handles fallback.
        return None

    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def resolve_kaggle_auth_env(
    base_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build a subprocess environment with Kaggle auth and return secret values to redact."""
    # Always copy the environment so we never mutate os.environ globally.
    child_env = dict(os.environ if base_env is None else base_env)
    secrets_to_redact: list[str] = []

    # 1. Use KAGGLE_API_TOKEN if it is already present in the environment.
    env_token = child_env.get(KAGGLE_API_TOKEN_ENV_VAR, "").strip()
    if env_token:
        child_env[KAGGLE_API_TOKEN_ENV_VAR] = env_token
        secrets_to_redact.append(env_token)
        return child_env, secrets_to_redact

    # 2. Read the token from Kaggle Secrets and pass it as KAGGLE_API_TOKEN for the CLI.
    secret_token = _load_kaggle_secret_token()
    if secret_token:
        child_env[KAGGLE_API_TOKEN_ENV_VAR] = secret_token
        secrets_to_redact.append(secret_token)
        return child_env, secrets_to_redact

    # 3. Allow already-configured local Kaggle CLI authentication.
    if _has_local_kaggle_auth(child_env):
        kaggle_key = child_env.get("KAGGLE_KEY", "").strip()
        if kaggle_key:
            secrets_to_redact.append(kaggle_key)
        return child_env, secrets_to_redact

    # 4. Stop with clear setup instructions when no authentication is configured.
    raise RuntimeError(
        "Kaggle authentication is not configured.\n"
        "Configure one of the following before uploading:\n"
        f"  - Kaggle Notebook: Add '{KAGGLE_SECRET_LABEL}' under Add-ons -> Secrets and attach it.\n"
        f"  - Local environment: Set {KAGGLE_API_TOKEN_ENV_VAR}, or configure ~/.kaggle/access_token "
        "or ~/.kaggle/kaggle.json (or KAGGLE_USERNAME and KAGGLE_KEY)."
    )


def redact_secrets(text: str, secrets: Sequence[str]) -> str:
    """Replace any secret values in command output with [REDACTED]."""
    sanitized = text
    for secret in secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized


def build_default_version_message(experiment_id: str, replaced_existing: bool = False) -> str:
    """Generate a concise default Kaggle Dataset version message."""
    if replaced_existing:
        return f"Update artifacts for {experiment_id}"
    return f"Add artifacts for {experiment_id}"


def build_kaggle_version_command(
    kaggle_executable: str,
    upload_dir: Path,
    message: str,
) -> list[str]:
    """Build the official Kaggle CLI command for uploading a new dataset version."""
    # Use --dir-mode zip so subdirectories like experiment_01/ are never skipped.
    # Never include --delete-old-versions so earlier dataset versions remain intact.
    return [
        kaggle_executable,
        "datasets",
        "version",
        "-p",
        str(upload_dir),
        "-m",
        message,
        "--dir-mode",
        "zip",
    ]


def run_kaggle_upload(
    upload_dir: Path,
    message: str,
    auth_env: Mapping[str, str],
    secrets_to_redact: Sequence[str] = (),
) -> subprocess.CompletedProcess[str]:
    """Invoke the official Kaggle CLI and verify the upload succeeded."""
    # Confirm the kaggle CLI executable is installed and reachable on PATH.
    kaggle_executable = shutil.which("kaggle", path=auth_env.get("PATH"))
    if kaggle_executable is None:
        raise FileNotFoundError(
            "Kaggle CLI ('kaggle') was not found on PATH. "
            "Install the 'kaggle' package or run inside a Kaggle Notebook."
        )

    command = build_kaggle_version_command(
        kaggle_executable=kaggle_executable,
        upload_dir=upload_dir,
        message=message,
    )

    # Run without shell=True and pass credentials securely via environment variables.
    completed = subprocess.run(
        command,
        env=dict(auth_env),
        capture_output=True,
        text=True,
        check=False,
    )

    # Redact any potential token echo from stdout/stderr before surfacing details.
    stdout_clean = redact_secrets(completed.stdout or "", secrets_to_redact).strip()
    stderr_clean = redact_secrets(completed.stderr or "", secrets_to_redact).strip()

    if completed.returncode != 0:
        details = "\n".join(part for part in (stdout_clean, stderr_clean) if part)
        if details:
            raise RuntimeError(
                f"Kaggle CLI upload failed with exit code {completed.returncode}:\n{details}"
            )
        raise RuntimeError(
            f"Kaggle CLI upload failed with exit code {completed.returncode}."
        )

    return subprocess.CompletedProcess(
        args=completed.args,
        returncode=completed.returncode,
        stdout=stdout_clean,
        stderr=stderr_clean,
    )


def print_summary(
    summary: dict[str, Any],
    message: str,
    dry_run: bool,
    upload_status: str,
) -> None:
    """Print a clear upload summary without ever including credentials."""
    print(f"Experiment ID     : {summary['experiment_id']}")
    print(f"Target dataset    : {summary['dataset_slug']}")
    print(f"Base snapshot     : {summary['snapshot_dir']}")
    print(f"Upload directory  : {summary['upload_dir']}")
    print(f"Version message   : {message}")
    print(f"Dry run           : {'Yes' if dry_run else 'No'}")
    print(f"Total upload size : {format_size(summary['total_size_bytes'])}")
    print(f"Files included ({len(summary['included_files'])}):")
    for rel_path in summary["included_files"]:
        print(f"  - {rel_path}")
    print(f"Upload result     : {upload_status}")


def parse_args() -> argparse.Namespace:
    """Parse command-line options for uploading experiment artifacts to Kaggle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment_id",
        help="Experiment identifier to upload (e.g., experiment_01).",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Custom Kaggle Dataset version description.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing folder for this experiment in the dataset snapshot.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Explicit path to the existing Kaggle Dataset snapshot directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and validate the upload snapshot without uploading to Kaggle.",
    )
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=DEFAULT_STAGING_ROOT,
        help=f"Base staging directory containing collected artifacts (default: {DEFAULT_STAGING_ROOT}).",
    )
    parser.add_argument(
        "--upload-root",
        type=Path,
        default=DEFAULT_UPLOAD_ROOT,
        help=f"Base local directory for prepared dataset snapshots (default: {DEFAULT_UPLOAD_ROOT}).",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=None,
        help=(
            "Optional explicit path to checkpoint_comparison.csv "
            f"(default lookup: <staging_dir>/{ANALYSIS_COMPARISON_CSV_REL_PATH.as_posix()})."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Run the Kaggle artifact uploader CLI with safe error handling."""
    args = parse_args()
    secrets_to_redact: list[str] = []
    try:
        # Prepare and validate the complete upload snapshot before checking/running upload.
        summary = prepare_upload_snapshot(
            experiment_id=args.experiment_id,
            staging_root=args.staging_root,
            dataset_dir=args.dataset_dir,
            upload_root=args.upload_root,
            overwrite=args.overwrite,
            comparison_csv=args.comparison_csv,
        )
        version_message = (
            args.message.strip()
            if args.message and args.message.strip()
            else build_default_version_message(
                summary["experiment_id"],
                replaced_existing=summary["replaced_existing"],
            )
        )

        # In dry-run mode, report everything prepared and skip credentials and upload.
        if args.dry_run:
            print_summary(
                summary=summary,
                message=version_message,
                dry_run=True,
                upload_status="Dry run completed; no upload performed.",
            )
            return 0

        # Resolve authentication only when performing a real upload.
        auth_env, secrets_to_redact = resolve_kaggle_auth_env()
        completed = run_kaggle_upload(
            upload_dir=summary["upload_dir"],
            message=version_message,
            auth_env=auth_env,
            secrets_to_redact=secrets_to_redact,
        )
        status = "Uploaded successfully."
        if completed.stdout:
            status = f"{status} ({completed.stdout})"
        print_summary(
            summary=summary,
            message=version_message,
            dry_run=False,
            upload_status=status,
        )
        return 0
    except (FileExistsError, FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Error: {redact_secrets(str(exc), secrets_to_redact)}", file=sys.stderr)
        return 1
    except OSError as exc:
        detail = redact_secrets(exc.strerror or str(exc), secrets_to_redact)
        if exc.filename:
            print(f"Error: Filesystem error for '{exc.filename}': {detail}", file=sys.stderr)
        else:
            print(f"Error: Filesystem error: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
