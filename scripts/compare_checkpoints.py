"""Compare best.pt and last.pt checkpoints for an EdgeNav experiment.

Evaluates both checkpoints from the persistent Kaggle artifact dataset (or from
explicit ``--best-checkpoint`` / ``--last-checkpoint`` paths) on the same
processed validation split using identical Ultralytics ``model.val()`` settings:

- ``imgsz=640`` (default, configurable via ``--imgsz``)
- ``conf=0.001`` (Ultralytics detection validation default so the full
  Precision-Recall curve is used for mAP50 and mAP50-95; configurable via
  ``--conf``)
- ``iou=0.70`` (Ultralytics NMS IoU threshold during validation; configurable
  via ``--iou``)

Saves overall and per-class Precision, Recall, mAP50, and mAP50-95 results (plus
``last.pt - best.pt`` deltas) to ``results/experiment_01/checkpoint_comparison.csv``
by default, and prints a readable summary highlighting ``cone`` performance.

This script never trains, modifies, or deletes checkpoints, dataset labels, or
training configuration files.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

# Reuse dataset discovery, ID validation, and SHA-256 helpers from upload_artifacts.py.
try:
    from scripts.upload_artifacts import (
        DEFAULT_KAGGLE_INPUT_CANDIDATES,
        compute_sha256,
        resolve_dataset_dir,
        validate_experiment_id,
    )
except ImportError:
    from upload_artifacts import (  # type: ignore[no-redef]
        DEFAULT_KAGGLE_INPUT_CANDIDATES,
        compute_sha256,
        resolve_dataset_dir,
        validate_experiment_id,
    )


# Default Experiment 01 identifiers and repository-relative paths.
DEFAULT_EXPERIMENT_ID = "experiment_01"
DEFAULT_DATA_YAML = Path("data/processed/navigation/data.yaml")
DEFAULT_OUTPUT_CSV = Path("results/experiment_01/checkpoint_comparison.csv")
DEFAULT_SPLIT = "val"

# Default Ultralytics validation settings shared identically by both checkpoints.
DEFAULT_IMAGE_SIZE = 640
DEFAULT_CONF_THRESHOLD = 0.001  # Low threshold preserves the full PR curve for mAP.
DEFAULT_IOU_THRESHOLD = 0.70    # Standard Ultralytics validation NMS IoU threshold.
DEFAULT_BATCH_SIZE = 16

# Fallback class name mapping matching EdgeNav's processed 3-class dataset.
DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "cone",
    1: "stop_sign",
    2: "person",
}
HIGHLIGHT_CLASS_NAME = "cone"

# Metric columns saved in the comparison CSV and displayed in the report.
METRIC_FIELDS = ("precision", "recall", "mAP50", "mAP50-95")
CSV_COLUMNS = (
    "experiment_id",
    "checkpoint",
    "checkpoint_path",
    "checkpoint_sha256",
    "class_id",
    "class_name",
    "precision",
    "recall",
    "mAP50",
    "mAP50-95",
    "split",
    "imgsz",
    "conf_threshold",
    "iou_threshold",
    "batch",
    "device",
    "data_yaml",
)


def validate_eval_settings(
    imgsz: int,
    conf: float,
    iou: float,
    batch: int,
) -> None:
    """Confirm evaluation settings are valid numeric ranges."""
    # Image size must be a positive number of pixels.
    if imgsz <= 0:
        raise ValueError(f"Image size (--imgsz) must be positive, got {imgsz}.")
    # Confidence and IoU thresholds must be real numbers between 0 and 1.
    if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        raise ValueError(f"Confidence threshold (--conf) must be in [0, 1], got {conf}.")
    if not math.isfinite(iou) or not (0.0 <= iou <= 1.0):
        raise ValueError(f"IoU threshold (--iou) must be in [0, 1], got {iou}.")
    # Batch size must be at least 1 image per step.
    if batch <= 0:
        raise ValueError(f"Batch size (--batch) must be positive, got {batch}.")


def _validate_existing_file(path: Path, label: str) -> Path:
    """Confirm a required file exists, is not a broken symlink, and is non-empty."""
    # Check for a broken shortcut (symlink) before resolving the real path.
    expanded = path.expanduser()
    if expanded.is_symlink() and not expanded.exists():
        raise FileNotFoundError(f"{label} is a broken symlink: {expanded}.")
    # Turn relative paths into full paths and confirm the file actually exists.
    resolved = expanded.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} does not exist: {resolved}.")
    # Reject folders or special paths where a normal file is expected.
    if not resolved.is_file():
        raise ValueError(f"{label} is not a regular file: {resolved}.")
    # Reject empty files so corrupted/truncated inputs fail right away.
    if resolved.stat().st_size == 0:
        raise ValueError(f"{label} is empty (0 bytes): {resolved}.")
    return resolved


def resolve_checkpoint_paths(
    experiment_id: str,
    *,
    dataset_dir: Path | None = None,
    best_checkpoint: Path | None = None,
    last_checkpoint: Path | None = None,
    kaggle_input_candidates: Sequence[Path] = DEFAULT_KAGGLE_INPUT_CANDIDATES,
) -> tuple[dict[str, Path], Path | None]:
    """Locate and validate best.pt and last.pt without hardcoding Kaggle paths."""
    artifact_exp_dir: Path | None = None

    # Only look up the persistent artifact dataset if either checkpoint path is omitted.
    if best_checkpoint is None or last_checkpoint is None:
        resolved_dataset_dir = resolve_dataset_dir(
            dataset_dir=dataset_dir,
            kaggle_input_candidates=kaggle_input_candidates,
        )
        # Build the path to this experiment's subfolder inside the artifact dataset.
        artifact_exp_dir = resolved_dataset_dir / experiment_id
        if artifact_exp_dir.is_symlink() and not artifact_exp_dir.exists():
            raise NotADirectoryError(
                f"Experiment artifact folder is a broken symlink: {artifact_exp_dir}."
            )
        if not artifact_exp_dir.exists():
            raise FileNotFoundError(
                f"Experiment '{experiment_id}' folder not found in artifact dataset: "
                f"{artifact_exp_dir}."
            )
        if not artifact_exp_dir.is_dir():
            raise NotADirectoryError(
                f"Experiment artifact path is not a directory: {artifact_exp_dir}."
            )

    # Use explicit checkpoint paths if given; otherwise pick best.pt and last.pt from the dataset.
    best_path = (
        best_checkpoint
        if best_checkpoint is not None
        else artifact_exp_dir / "best.pt"  # type: ignore[operator]
    )
    last_path = (
        last_checkpoint
        if last_checkpoint is not None
        else artifact_exp_dir / "last.pt"  # type: ignore[operator]
    )

    # Verify both checkpoint files exist and are non-empty before running evaluation.
    resolved_checkpoints = {
        "best.pt": _validate_existing_file(best_path, "best.pt checkpoint"),
        "last.pt": _validate_existing_file(last_path, "last.pt checkpoint"),
    }
    return resolved_checkpoints, artifact_exp_dir


def verify_checkpoints_against_metadata(
    checkpoint_paths: dict[str, Path],
    metadata_path: Path | None,
) -> dict[str, str]:
    """Compute SHA-256 hashes and verify them against metadata.json when available."""
    # Calculate the current fingerprint (SHA-256 hash) for both checkpoint files.
    hashes = {name: compute_sha256(path) for name, path in checkpoint_paths.items()}

    # Skip hash matching if metadata.json is absent; fail loudly if it exists but is corrupt.
    if metadata_path is None or not metadata_path.is_file():
        return hashes

    # Load metadata.json and make sure it contains a valid JSON object.
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse metadata file '{metadata_path}': {exc}") from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"Expected JSON object in metadata file '{metadata_path}'.")

    # Stop if there is no checkpoints section to compare hashes against.
    checkpoints_meta = metadata.get("checkpoints")
    if not isinstance(checkpoints_meta, dict):
        return hashes

    # Compare each checkpoint's real hash against the hash saved during collection.
    for name, actual_sha256 in hashes.items():
        entry = checkpoints_meta.get(name)
        if not isinstance(entry, dict):
            continue
        expected_sha256 = entry.get("sha256")
        if isinstance(expected_sha256, str) and expected_sha256.strip():
            expected_clean = expected_sha256.strip().lower()
            if actual_sha256.lower() != expected_clean:
                raise RuntimeError(
                    f"Checkpoint integrity check failed for '{name}': "
                    f"actual SHA-256 ({actual_sha256}) does not match "
                    f"metadata.json SHA-256 ({expected_clean})."
                )
    return hashes


def _to_finite_float(value: Any, label: str) -> float:
    """Convert a scalar or 0-D tensor/array value into a finite Python float."""
    # Convert the raw metric value (for example a numpy or torch number) into a normal float.
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Could not convert metric '{label}' to float: {value!r}") from exc
    # Reject NaN or infinity so broken values are never silently written to the CSV.
    if not math.isfinite(numeric):
        raise RuntimeError(f"Metric '{label}' is not finite: {numeric!r}")
    return numeric


def _default_model_loader(checkpoint_path: Path) -> Any:
    """Load a YOLO model lazily so this script stays importable without Ultralytics."""
    # Only import ultralytics when actually evaluating a checkpoint (helps testing and --help).
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is required to run checkpoint evaluation. "
            "Install dependencies from requirements.txt or run inside Kaggle."
        ) from exc
    return YOLO(str(checkpoint_path))


def _resolve_class_name(model_names: Any, class_id: int) -> str:
    """Look up a readable class name from the model's names mapping or EdgeNav defaults."""
    # Check dictionary-style names first (supports both int and string keys).
    if isinstance(model_names, dict):
        if class_id in model_names:
            return str(model_names[class_id])
        if str(class_id) in model_names:
            return str(model_names[str(class_id)])
    # Also handle list/tuple-style names indexed by class ID.
    elif isinstance(model_names, (list, tuple)) and 0 <= class_id < len(model_names):
        return str(model_names[class_id])
    # Fall back to EdgeNav's standard 3-class mapping if model names are missing.
    return DEFAULT_CLASS_NAMES.get(class_id, f"class_{class_id}")


def extract_validation_metrics(val_results: Any, model_names: Any = None) -> dict[str, dict[str, Any]]:
    """Extract overall and per-class P, R, mAP50, and mAP50-95 from Ultralytics DetMetrics."""
    # Confirm Ultralytics returned bounding-box validation metrics.
    box = getattr(val_results, "box", None)
    if box is None:
        raise RuntimeError("Validation results do not contain bounding-box metrics ('box').")

    # Prefer model names passed directly; otherwise check names attached to val_results.
    names = model_names if model_names is not None else getattr(val_results, "names", None)

    # Save overall (mean across classes) Precision, Recall, mAP50, and mAP50-95.
    extracted: dict[str, dict[str, Any]] = {
        "all": {
            "class_id": "all",
            "class_name": "overall",
            "precision": _to_finite_float(box.mp, "overall precision (mp)"),
            "recall": _to_finite_float(box.mr, "overall recall (mr)"),
            "mAP50": _to_finite_float(box.map50, "overall mAP50"),
            "mAP50-95": _to_finite_float(box.map, "overall mAP50-95"),
        }
    }

    # Read which class IDs have validation metrics available.
    class_indices = getattr(box, "ap_class_index", None)
    if class_indices is None:
        raise RuntimeError("Validation results are missing 'box.ap_class_index'.")

    # Pull out Precision, Recall, mAP50, and mAP50-95 for each individual class.
    class_result_fn = getattr(box, "class_result", None)
    for position, raw_cls_id in enumerate(class_indices):
        class_id = int(raw_cls_id)
        class_name = _resolve_class_name(names, class_id)
        # Use Ultralytics' helper method when available; otherwise read the metric arrays directly.
        if callable(class_result_fn):
            p, r, ap50, ap = class_result_fn(position)
        else:
            p = box.p[position]
            r = box.r[position]
            ap50 = box.ap50[position]
            ap = box.ap[position]

        extracted[str(class_id)] = {
            "class_id": str(class_id),
            "class_name": class_name,
            "precision": _to_finite_float(p, f"{class_name} precision"),
            "recall": _to_finite_float(r, f"{class_name} recall"),
            "mAP50": _to_finite_float(ap50, f"{class_name} mAP50"),
            "mAP50-95": _to_finite_float(ap, f"{class_name} mAP50-95"),
        }

    return extracted


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    data_yaml: Path,
    imgsz: int,
    conf: float,
    iou: float,
    batch: int,
    split: str = DEFAULT_SPLIT,
    device: str | int | None = None,
    model_loader: Callable[[Path], Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run read-only validation for one checkpoint inside a temp output folder."""
    # Load the checkpoint using Ultralytics (or a fake loader during unit tests).
    loader = _default_model_loader if model_loader is None else model_loader
    model = loader(checkpoint_path)

    # Send any temporary Ultralytics validation files to a temp folder that auto-deletes.
    with tempfile.TemporaryDirectory(prefix="edgenav-val-") as tmp_dir:
        # Build explicit validation settings so both checkpoints run identically.
        val_kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "split": split,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "batch": batch,
            "plots": False,
            "save_json": False,
            "save_txt": False,
            "verbose": False,
            "project": tmp_dir,
            "name": checkpoint_path.stem,
            "exist_ok": True,
        }
        # Only pass device if the user asked for a specific GPU or CPU.
        if device is not None:
            val_kwargs["device"] = device

        # Run read-only validation (never calls model.train()).
        val_results = model.val(**val_kwargs)

    # Pull out clean overall and per-class metric dictionaries.
    model_names = getattr(model, "names", None)
    return extract_validation_metrics(val_results, model_names=model_names)


def _ordered_class_keys(metrics_by_class: dict[str, dict[str, Any]]) -> list[str]:
    """Return 'all' first, followed by class IDs sorted numerically."""
    # Keep "overall" at the top, then sort numeric class IDs (0, 1, 2, ...).
    numeric_keys = sorted(
        (key for key in metrics_by_class if key != "all"),
        key=lambda key: int(key),
    )
    return ["all", *numeric_keys]


def build_comparison_rows(
    *,
    experiment_id: str,
    checkpoint_paths: dict[str, Path],
    checkpoint_hashes: dict[str, str],
    metrics_by_checkpoint: dict[str, dict[str, dict[str, Any]]],
    data_yaml: Path,
    split: str,
    imgsz: int,
    conf: float,
    iou: float,
    batch: int,
    device: str | int | None,
) -> list[dict[str, Any]]:
    """Build CSV rows for best.pt, last.pt, and (last.pt - best.pt) deltas."""
    best_metrics = metrics_by_checkpoint["best.pt"]
    last_metrics = metrics_by_checkpoint["last.pt"]

    # Confirm both checkpoints were evaluated on the exact same class set before subtracting.
    if set(best_metrics.keys()) != set(last_metrics.keys()):
        raise RuntimeError(
            "Checkpoint evaluations returned different class sets: "
            f"best.pt={sorted(best_metrics.keys())}, last.pt={sorted(last_metrics.keys())}."
        )

    # Keep all evaluation settings attached to every CSV row so results stay self-contained.
    class_keys = _ordered_class_keys(best_metrics)
    common_settings = {
        "experiment_id": experiment_id,
        "split": split,
        "imgsz": imgsz,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "batch": batch,
        "device": "auto" if device is None else str(device),
        "data_yaml": str(data_yaml),
    }

    rows: list[dict[str, Any]] = []
    # Add rows for each checkpoint first (best.pt, then last.pt).
    for ckpt_name in ("best.pt", "last.pt"):
        ckpt_metrics = metrics_by_checkpoint[ckpt_name]
        for class_key in class_keys:
            entry = ckpt_metrics[class_key]
            rows.append(
                {
                    **common_settings,
                    "checkpoint": ckpt_name,
                    "checkpoint_path": str(checkpoint_paths[ckpt_name]),
                    "checkpoint_sha256": checkpoint_hashes[ckpt_name],
                    "class_id": entry["class_id"],
                    "class_name": entry["class_name"],
                    "precision": round(entry["precision"], 6),
                    "recall": round(entry["recall"], 6),
                    "mAP50": round(entry["mAP50"], 6),
                    "mAP50-95": round(entry["mAP50-95"], 6),
                }
            )

    # Add delta rows showing how last.pt changed relative to best.pt (last - best).
    for class_key in class_keys:
        best_entry = best_metrics[class_key]
        last_entry = last_metrics[class_key]
        rows.append(
            {
                **common_settings,
                "checkpoint": "delta_last_minus_best",
                "checkpoint_path": "",
                "checkpoint_sha256": "",
                "class_id": best_entry["class_id"],
                "class_name": best_entry["class_name"],
                "precision": round(last_entry["precision"] - best_entry["precision"], 6),
                "recall": round(last_entry["recall"] - best_entry["recall"], 6),
                "mAP50": round(last_entry["mAP50"] - best_entry["mAP50"], 6),
                "mAP50-95": round(last_entry["mAP50-95"] - best_entry["mAP50-95"], 6),
            }
        )

    return rows


def write_comparison_csv(output_path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Write comparison rows atomically so failures never leave a truncated CSV."""
    # Make sure the output path is not an existing folder.
    resolved_output = output_path.expanduser().resolve()
    if resolved_output.exists() and resolved_output.is_dir():
        raise IsADirectoryError(f"Output path is a directory, expected a CSV file: {resolved_output}.")

    # Create parent folders (like results/experiment_01/) if they do not exist yet.
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary sibling file first, then rename it into place safely.
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved_output.stem}.",
        suffix=".tmp",
        dir=resolved_output.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with open(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        tmp_path.replace(resolved_output)
    except Exception:
        # Remove the leftover temp file if writing or renaming fails.
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return resolved_output


def compare_checkpoints(
    experiment_id: str = DEFAULT_EXPERIMENT_ID,
    *,
    dataset_dir: Path | None = None,
    best_checkpoint: Path | None = None,
    last_checkpoint: Path | None = None,
    data_yaml: Path = DEFAULT_DATA_YAML,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    conf: float = DEFAULT_CONF_THRESHOLD,
    iou: float = DEFAULT_IOU_THRESHOLD,
    batch: int = DEFAULT_BATCH_SIZE,
    device: str | int | None = None,
    kaggle_input_candidates: Sequence[Path] = DEFAULT_KAGGLE_INPUT_CANDIDATES,
    model_loader: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Validate inputs, evaluate best.pt and last.pt identically, and save the CSV."""
    # Step 1: Validate ID, settings, validation dataset YAML, and checkpoint files.
    validated_id = validate_experiment_id(experiment_id)
    validate_eval_settings(imgsz=imgsz, conf=conf, iou=iou, batch=batch)
    resolved_data_yaml = _validate_existing_file(data_yaml, "Validation dataset YAML")

    checkpoint_paths, artifact_exp_dir = resolve_checkpoint_paths(
        validated_id,
        dataset_dir=dataset_dir,
        best_checkpoint=best_checkpoint,
        last_checkpoint=last_checkpoint,
        kaggle_input_candidates=kaggle_input_candidates,
    )

    # Check SHA-256 hashes against metadata.json only when both checkpoints come from the dataset folder.
    metadata_path = (
        artifact_exp_dir / "metadata.json"
        if (artifact_exp_dir is not None and best_checkpoint is None and last_checkpoint is None)
        else None
    )
    hashes_before = verify_checkpoints_against_metadata(checkpoint_paths, metadata_path)

    # Step 2: Evaluate both checkpoints with identical read-only validation settings.
    metrics_by_checkpoint: dict[str, dict[str, dict[str, Any]]] = {}
    for ckpt_name in ("best.pt", "last.pt"):
        metrics_by_checkpoint[ckpt_name] = evaluate_checkpoint(
            checkpoint_paths[ckpt_name],
            data_yaml=resolved_data_yaml,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            batch=batch,
            split=DEFAULT_SPLIT,
            device=device,
            model_loader=model_loader,
        )

    # Step 3: Confirm neither checkpoint was modified during evaluation.
    for ckpt_name, ckpt_path in checkpoint_paths.items():
        hash_after = compute_sha256(ckpt_path)
        if hash_after != hashes_before[ckpt_name]:
            raise RuntimeError(
                f"Checkpoint '{ckpt_name}' changed during evaluation! "
                f"Before: {hashes_before[ckpt_name]}, After: {hash_after}."
            )

    # Step 4: Build comparison rows and save results atomically to CSV.
    rows = build_comparison_rows(
        experiment_id=validated_id,
        checkpoint_paths=checkpoint_paths,
        checkpoint_hashes=hashes_before,
        metrics_by_checkpoint=metrics_by_checkpoint,
        data_yaml=resolved_data_yaml,
        split=DEFAULT_SPLIT,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        batch=batch,
        device=device,
    )
    saved_csv = write_comparison_csv(output_csv, rows)

    return {
        "experiment_id": validated_id,
        "checkpoint_paths": checkpoint_paths,
        "checkpoint_hashes": hashes_before,
        "metrics_by_checkpoint": metrics_by_checkpoint,
        "output_csv": saved_csv,
        "data_yaml": resolved_data_yaml,
        "split": DEFAULT_SPLIT,
        "imgsz": imgsz,
        "conf": conf,
        "iou": iou,
        "batch": batch,
        "device": "auto" if device is None else str(device),
    }


def _find_class_key_by_name(
    metrics_by_class: dict[str, dict[str, Any]],
    target_name: str,
) -> str | None:
    """Find the class key matching ``target_name`` (case-insensitive)."""
    # Search every class entry by name ignoring uppercase/lowercase differences.
    for key, entry in metrics_by_class.items():
        if entry["class_name"].lower() == target_name.lower():
            return key
    return None


def format_comparison_report(result: dict[str, Any]) -> str:
    """Format a readable comparison table highlighting cone performance changes."""
    best_metrics = result["metrics_by_checkpoint"]["best.pt"]
    last_metrics = result["metrics_by_checkpoint"]["last.pt"]
    class_keys = _ordered_class_keys(best_metrics)

    # Print the header block with every setting and file fingerprint used in this run.
    lines = [
        "=" * 78,
        f"CHECKPOINT COMPARISON — {result['experiment_id']}",
        "=" * 78,
        f"Validation YAML : {result['data_yaml']}",
        f"Split           : {result['split']}",
        f"Image size      : {result['imgsz']}",
        f"Conf threshold  : {result['conf']}  (Ultralytics val default preserves full PR curve)",
        f"IoU threshold   : {result['iou']}  (Ultralytics val NMS IoU threshold)",
        f"Batch / Device  : {result['batch']} / {result['device']}",
        f"best.pt         : {result['checkpoint_paths']['best.pt']} "
        f"(sha256: {result['checkpoint_hashes']['best.pt'][:12]}...)",
        f"last.pt         : {result['checkpoint_paths']['last.pt']} "
        f"(sha256: {result['checkpoint_hashes']['last.pt'][:12]}...)",
        f"Saved CSV       : {result['output_csv']}",
        "",
        f"{'Class':<12} {'Metric':<10} {'best.pt':>10} {'last.pt':>10} {'Δ (last-best)':>15}",
        "-" * 61,
    ]

    # Add one row per metric for overall and each individual class.
    for key in class_keys:
        label = best_metrics[key]["class_name"]
        for metric in METRIC_FIELDS:
            best_val = best_metrics[key][metric]
            last_val = last_metrics[key][metric]
            delta = last_val - best_val
            lines.append(
                f"{label:<12} {metric:<10} {best_val:>10.5f} {last_val:>10.5f} {delta:>+15.5f}"
            )
        lines.append("-" * 61)

    # Highlight cone performance explicitly without inventing conclusions.
    lines.append("")
    lines.append("Cone Performance Highlight (last.pt vs best.pt):")
    cone_key = _find_class_key_by_name(best_metrics, HIGHLIGHT_CLASS_NAME)
    if cone_key is None:
        lines.append("  Cone class was not present in the validation metrics.")
    else:
        # Compare each cone metric and state factually which checkpoint scored higher.
        for metric in METRIC_FIELDS:
            best_val = best_metrics[cone_key][metric]
            last_val = last_metrics[cone_key][metric]
            delta = last_val - best_val
            if math.isclose(delta, 0.0, abs_tol=1e-9):
                comparison = "tied"
            elif delta > 0:
                comparison = "higher in last.pt"
            else:
                comparison = "higher in best.pt"
            lines.append(
                f"  - {metric:<9}: best={best_val:.5f}, last={last_val:.5f}, "
                f"delta={delta:+.5f} ({comparison})"
            )

    lines.append("=" * 78)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for comparing best.pt and last.pt."""
    # Set up CLI flags so artifact paths and validation settings stay configurable.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-id",
        default=DEFAULT_EXPERIMENT_ID,
        help=f"Experiment identifier inside the artifact dataset (default: {DEFAULT_EXPERIMENT_ID}).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path to the persistent EdgeNav Experiment Artifacts dataset directory.",
    )
    parser.add_argument(
        "--best-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to best.pt (overrides dataset lookup).",
    )
    parser.add_argument(
        "--last-checkpoint",
        type=Path,
        default=None,
        help="Optional explicit path to last.pt (overrides dataset lookup).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help=f"Processed validation dataset YAML (default: {DEFAULT_DATA_YAML}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Destination CSV path (default: {DEFAULT_OUTPUT_CSV}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Validation image size for both checkpoints (default: {DEFAULT_IMAGE_SIZE}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=(
            f"Validation confidence threshold (default: {DEFAULT_CONF_THRESHOLD}, "
            "matching Ultralytics val default to preserve the PR curve for mAP)."
        ),
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help=(
            f"Validation NMS IoU threshold (default: {DEFAULT_IOU_THRESHOLD}, "
            "matching Ultralytics val default)."
        ),
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Validation batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device passed to Ultralytics (e.g., '0' or 'cpu'). Auto-selected if omitted.",
    )
    return parser.parse_args()


def main() -> int:
    """Run checkpoint comparison CLI and route errors cleanly to stderr."""
    # Read command-line arguments and run the comparison workflow.
    args = parse_args()
    try:
        result = compare_checkpoints(
            experiment_id=args.experiment_id,
            dataset_dir=args.dataset_dir,
            best_checkpoint=args.best_checkpoint,
            last_checkpoint=args.last_checkpoint,
            data_yaml=args.data,
            output_csv=args.output,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            batch=args.batch,
            device=args.device,
        )
    # Print expected validation/evaluation errors cleanly to stderr.
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    # Print filesystem problems (disk full, permission denied, etc.) without a raw traceback.
    except OSError as exc:
        detail = exc.strerror or str(exc)
        if exc.filename:
            print(f"Error: Filesystem error for '{exc.filename}': {detail}", file=sys.stderr)
        else:
            print(f"Error: Filesystem error: {detail}", file=sys.stderr)
        return 1

    # Print the readable comparison report to stdout on success.
    print(format_comparison_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
