import errno
import hashlib
import json
from pathlib import Path

import scripts.publish_experiment as pe


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest for small in-memory test payloads."""
    return hashlib.sha256(data).hexdigest()


def _make_staging_dir(
    staging_root: Path,
    experiment_id: str = "experiment_01",
    *,
    best_bytes: bytes = b"fake-best-checkpoint",
    last_bytes: bytes = b"fake-last-checkpoint",
    results_text: str | None = None,
    args_text: str | None = None,
    metadata_override: dict | None = None,
    include_checkpoints: bool = True,
) -> Path:
    """Create a temporary fake staging directory mimicking collect_artifacts.py output."""
    staging_dir = staging_root / experiment_id
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Write fake lightweight training outputs.
    csv_text = (
        results_text
        if results_text is not None
        else (
            "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n"
            "1,0.75,0.68,0.80,0.48,1.20\n"
            "2,0.82,0.74,0.78,0.52,1.05\n"
        )
    )
    yaml_text = (
        args_text
        if args_text is not None
        else (
            "task: detect\n"
            "model: weights/yolo26n.pt\n"
            "data: data/processed/navigation/data.yaml\n"
            "epochs: 50\n"
            "imgsz: 640\n"
            "batch: 16\n"
            "custom_flag: true\n"
        )
    )
    (staging_dir / "results.csv").write_text(csv_text, encoding="utf-8")
    (staging_dir / "args.yaml").write_text(yaml_text, encoding="utf-8")

    # Optionally write fake checkpoint placeholders (never real model weights).
    if include_checkpoints:
        (staging_dir / "best.pt").write_bytes(best_bytes)
        (staging_dir / "last.pt").write_bytes(last_bytes)

    metadata = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "collection_timestamp": "2026-12-21T03:00:00+00:00",
        "source_run_dir": f"/tmp/runs/detect/{experiment_id}",
        "git_commit_hash": "abc123def456",
        "git_branch": "experiments",
        "git_is_dirty": False,
        "checkpoints": {
            "best.pt": {
                "filename": "best.pt",
                "source_relative_path": "weights/best.pt",
                "size_bytes": len(best_bytes),
                "sha256": _sha256(best_bytes),
            },
            "last.pt": {
                "filename": "last.pt",
                "source_relative_path": "weights/last.pt",
                "size_bytes": len(last_bytes),
                "sha256": _sha256(last_bytes),
            },
        },
        "artifacts": {
            "results.csv": {
                "filename": "results.csv",
                "source_relative_path": "results.csv",
                "size_bytes": len(csv_text.encode("utf-8")),
                "sha256": _sha256(csv_text.encode("utf-8")),
            },
            "args.yaml": {
                "filename": "args.yaml",
                "source_relative_path": "args.yaml",
                "size_bytes": len(yaml_text.encode("utf-8")),
                "sha256": _sha256(yaml_text.encode("utf-8")),
            },
        },
        "training_config": {
            "task": "detect",
            "model": "weights/yolo26n.pt",
            "data": "data/processed/navigation/data.yaml",
            "epochs": 50,
            "imgsz": 640,
            "batch": 16,
            "custom_flag": True,
        },
        "validation_metrics": {
            "epochs_recorded": 2,
            "available_metric_columns": [
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            ],
            "available_val_loss_columns": ["val/box_loss"],
            "final_epoch": {
                "epoch": 2,
                "metrics": {
                    "metrics/precision(B)": 0.82,
                    "metrics/recall(B)": 0.74,
                    "metrics/mAP50(B)": 0.78,
                    "metrics/mAP50-95(B)": 0.52,
                },
                "val_losses": {"val/box_loss": 1.05},
            },
            "best_epoch_by_fitness": {
                "selection_criterion": "highest_fitness",
                "selection_metric": "fitness",
                "fitness_formula": "0.1 * mAP50 + 0.9 * mAP50-95",
                "source_columns": {
                    "map50": "metrics/mAP50(B)",
                    "map50_95": "metrics/mAP50-95(B)",
                },
                "fitness": 0.546,
                "epoch": 2,
                "metrics": {
                    "metrics/precision(B)": 0.82,
                    "metrics/recall(B)": 0.74,
                    "metrics/mAP50(B)": 0.78,
                    "metrics/mAP50-95(B)": 0.52,
                },
                "val_losses": {"val/box_loss": 1.05},
            },
            "best_epoch_by_map50_95": {
                "selection_criterion": "highest_map50_95",
                "selection_metric": "metrics/mAP50-95(B)",
                "epoch": 2,
                "metrics": {
                    "metrics/precision(B)": 0.82,
                    "metrics/recall(B)": 0.74,
                    "metrics/mAP50(B)": 0.78,
                    "metrics/mAP50-95(B)": 0.52,
                },
                "val_losses": {"val/box_loss": 1.05},
            },
            "best_epoch": {
                "selection_metric": "metrics/mAP50-95(B)",
                "epoch": 2,
                "metrics": {
                    "metrics/precision(B)": 0.82,
                    "metrics/recall(B)": 0.74,
                    "metrics/mAP50(B)": 0.78,
                    "metrics/mAP50-95(B)": 0.52,
                },
                "val_losses": {"val/box_loss": 1.05},
            },
        },
    }
    if metadata_override is not None:
        metadata = metadata_override

    (staging_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return staging_dir


def test_normal_publish_creates_expected_structure_and_excludes_checkpoints(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    dest_dir, created_files = pe.publish_experiment(
        "experiment_01",
        description="Baseline 3-class YOLO26n navigation detector.",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )

    # Confirm the exact published layout and returned file list.
    assert dest_dir == (experiments_root / "experiment_01").resolve()
    rel_files = sorted(p.relative_to(dest_dir).as_posix() for p in dest_dir.rglob("*") if p.is_file())
    assert rel_files == [
        "README.md",
        "configs/args.yaml",
        "metadata.json",
        "results/results.csv",
    ]
    assert sorted(p.relative_to(dest_dir).as_posix() for p in created_files) == rel_files

    # Confirm no checkpoint binaries were copied into the published folder.
    assert list(dest_dir.rglob("*.pt")) == []

    # Confirm README contains real metadata values, hashes, links, and description.
    readme = (dest_dir / "README.md").read_text(encoding="utf-8")
    assert "# experiment_01" in readme
    assert "Baseline 3-class YOLO26n navigation detector." in readme
    assert "data/processed/navigation/data.yaml" in readme
    assert "Best Epoch by Ultralytics Fitness" in readme
    assert "Best Epoch by mAP50-95" in readme
    assert "0.54600" in readme
    assert _sha256(b"fake-best-checkpoint") in readme
    assert _sha256(b"fake-last-checkpoint") in readme
    assert "configs/args.yaml" in readme
    assert "results/results.csv" in readme
    assert "No experimental conclusions or dataset findings have been inferred." in readme

    # Confirm original staging artifacts (including fake checkpoints) remain untouched.
    assert (staging_dir / "best.pt").read_bytes() == b"fake-best-checkpoint"
    assert (staging_dir / "last.pt").read_bytes() == b"fake-last-checkpoint"


def test_publish_is_reusable_across_multiple_experiments(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    _make_staging_dir(staging_root, "experiment_01")
    _make_staging_dir(staging_root, "experiment_02", best_bytes=b"exp2-best")

    dir1, _ = pe.publish_experiment("experiment_01", staging_root=staging_root, experiments_root=experiments_root)
    dir2, _ = pe.publish_experiment("experiment_02", staging_root=staging_root, experiments_root=experiments_root)

    assert (dir1 / "README.md").read_text(encoding="utf-8").startswith("# experiment_01\n")
    readme2 = (dir2 / "README.md").read_text(encoding="utf-8")
    assert readme2.startswith("# experiment_02\n")
    assert _sha256(b"exp2-best") in readme2
    assert list(experiments_root.rglob("*.pt")) == []


def test_missing_staging_dir_and_missing_required_files_fail(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"

    # Missing staging directory altogether.
    try:
        pe.publish_experiment("experiment_01", staging_root=staging_root, experiments_root=experiments_root)
        raise AssertionError("Expected FileNotFoundError for missing staging dir")
    except FileNotFoundError as exc:
        assert "Staging directory does not exist" in str(exc)

    # Missing each required lightweight file individually.
    for missing_name in ("results.csv", "args.yaml", "metadata.json"):
        exp_id = f"missing_{missing_name.replace('.', '_')}"
        staging_dir = _make_staging_dir(staging_root, exp_id)
        (staging_dir / missing_name).unlink()
        try:
            pe.publish_experiment(exp_id, staging_root=staging_root, experiments_root=experiments_root)
            raise AssertionError(f"Expected FileNotFoundError when {missing_name} is missing")
        except FileNotFoundError as exc:
            assert missing_name in str(exc)
        assert not (experiments_root / exp_id).exists()


def test_invalid_metadata_and_hash_mismatch_fail(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"

    # Corrupted JSON in metadata.json.
    bad_json_dir = _make_staging_dir(staging_root, "exp_bad_json")
    (bad_json_dir / "metadata.json").write_text("{not valid json", encoding="utf-8")
    try:
        pe.publish_experiment("exp_bad_json", staging_root=staging_root, experiments_root=experiments_root)
        raise AssertionError("Expected ValueError for invalid JSON")
    except ValueError as exc:
        assert "Failed to parse" in str(exc)

    # Mismatched experiment_id inside metadata.json.
    _make_staging_dir(
        staging_root,
        "exp_wrong_id",
        metadata_override={"experiment_id": "other_exp"},
    )
    try:
        pe.publish_experiment("exp_wrong_id", staging_root=staging_root, experiments_root=experiments_root)
        raise AssertionError("Expected ValueError for mismatched experiment_id")
    except ValueError as exc:
        assert "mismatch" in str(exc)

    # Tampered results.csv no longer matches SHA-256 recorded in metadata.json.
    tampered_dir = _make_staging_dir(staging_root, "exp_tampered")
    (tampered_dir / "results.csv").write_text("epoch\n99\n", encoding="utf-8")
    try:
        pe.publish_experiment("exp_tampered", staging_root=staging_root, experiments_root=experiments_root)
        raise AssertionError("Expected RuntimeError for hash mismatch")
    except RuntimeError as exc:
        assert "integrity check failed" in str(exc).lower()


def test_invalid_experiment_ids_are_rejected(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"

    for bad_id in ("", "   ", ".", "..", "../escape", "a/b", r"a\b", "exp..01"):
        try:
            pe.publish_experiment(bad_id, staging_root=staging_root, experiments_root=experiments_root)
            raise AssertionError(f"Expected ValueError for invalid ID: {bad_id!r}")
        except ValueError:
            pass


def test_overwrite_protection_and_successful_overwrite(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"

    _make_staging_dir(staging_root, "experiment_01", best_bytes=b"v1-best")
    dest_dir, _ = pe.publish_experiment(
        "experiment_01",
        description="First run",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )

    # Prepare updated staging data and confirm overwrite=False is rejected.
    _make_staging_dir(staging_root, "experiment_01", best_bytes=b"v2-best")
    try:
        pe.publish_experiment(
            "experiment_01",
            description="Second run",
            staging_root=staging_root,
            experiments_root=experiments_root,
            overwrite=False,
        )
        raise AssertionError("Expected FileExistsError without overwrite=True")
    except FileExistsError:
        pass
    assert "First run" in (dest_dir / "README.md").read_text(encoding="utf-8")

    # Overwrite explicitly and verify new content replaced old cleanly.
    pe.publish_experiment(
        "experiment_01",
        description="Second run",
        staging_root=staging_root,
        experiments_root=experiments_root,
        overwrite=True,
    )
    readme = (dest_dir / "README.md").read_text(encoding="utf-8")
    assert "Second run" in readme
    assert _sha256(b"v2-best") in readme
    assert list(dest_dir.rglob("*.pt")) == []
    assert [p for p in experiments_root.iterdir() if p.name.startswith(".experiment_01.")] == []


def test_existing_published_record_preserved_when_overwrite_fails(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"

    staging_dir = _make_staging_dir(staging_root, "experiment_01", best_bytes=b"v1-best")
    dest_dir, _ = pe.publish_experiment(
        "experiment_01",
        description="Keep this record",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )

    # Corrupt the staging directory by deleting results.csv and retry with --overwrite.
    (staging_dir / "results.csv").unlink()
    try:
        pe.publish_experiment(
            "experiment_01",
            description="Should not overwrite",
            staging_root=staging_root,
            experiments_root=experiments_root,
            overwrite=True,
        )
        raise AssertionError("Expected FileNotFoundError for missing results.csv")
    except FileNotFoundError as exc:
        assert "results.csv" in str(exc)

    # Previously published record must remain completely unchanged.
    assert "Keep this record" in (dest_dir / "README.md").read_text(encoding="utf-8")
    assert (dest_dir / "results/results.csv").is_file()
    assert [p for p in experiments_root.iterdir() if p.name.startswith(".experiment_01.")] == []


def test_destination_file_and_broken_symlink_raise_not_a_directory(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    experiments_root.mkdir()
    _make_staging_dir(staging_root, "exp_file")
    _make_staging_dir(staging_root, "exp_link")

    # Regular file at destination must be rejected without deletion.
    dest_file = experiments_root / "exp_file"
    dest_file.write_text("keep me", encoding="utf-8")
    for overwrite in (False, True):
        try:
            pe.publish_experiment("exp_file", staging_root=staging_root, experiments_root=experiments_root, overwrite=overwrite)
            raise AssertionError("Expected NotADirectoryError for regular file")
        except NotADirectoryError as exc:
            assert "not a directory" in str(exc)
    assert dest_file.read_text(encoding="utf-8") == "keep me"

    # Broken symlink at destination must be rejected without modification.
    broken_link = experiments_root / "exp_link"
    broken_link.symlink_to(tmp_path / "missing_target")
    for overwrite in (False, True):
        try:
            pe.publish_experiment("exp_link", staging_root=staging_root, experiments_root=experiments_root, overwrite=overwrite)
            raise AssertionError("Expected NotADirectoryError for broken symlink")
        except NotADirectoryError as exc:
            assert "broken symlink" in str(exc)
    assert broken_link.is_symlink()


def test_missing_metadata_fields_render_not_available(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    _make_staging_dir(
        staging_root,
        "experiment_minimal",
        include_checkpoints=False,
        metadata_override={"experiment_id": "experiment_minimal"},
    )

    dest_dir, _ = pe.publish_experiment(
        "experiment_minimal",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )
    readme = (dest_dir / "README.md").read_text(encoding="utf-8")
    assert "Not provided." in readme
    assert "Not available" in readme
    assert "Checkpoint metadata is not available." in readme
    assert list(dest_dir.rglob("*.pt")) == []


def test_main_prints_created_files_and_git_status_and_routes_errors(tmp_path, monkeypatch, capsys):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    _make_staging_dir(staging_root, "experiment_01")

    monkeypatch.setattr(pe, "get_git_status_summary", lambda _root: "?? experiments/experiment_01/")
    monkeypatch.setattr(
        "sys.argv",
        [
            "publish_experiment.py",
            "experiment_01",
            "--staging-root",
            str(staging_root),
            "--experiments-root",
            str(experiments_root),
        ],
    )
    assert pe.main() == 0
    out = capsys.readouterr()
    assert "Experiment published successfully under:" in out.out
    assert "README.md" in out.out
    assert "Git status:" in out.out
    assert "?? experiments/experiment_01/" in out.out
    assert out.err == ""

    # Errors go to stderr without printing to stdout.
    monkeypatch.setattr(
        "sys.argv",
        [
            "publish_experiment.py",
            "experiment_01",
            "--staging-root",
            str(staging_root),
            "--experiments-root",
            str(experiments_root),
        ],
    )
    assert pe.main() == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.startswith("Error:")

    # OSError prints a concise filesystem error message without traceback.
    def raise_disk_full(**_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(experiments_root / "README.md"))

    monkeypatch.setattr(pe, "publish_experiment", raise_disk_full)
    assert pe.main() == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert "Error: Filesystem error" in out.err
    assert "No space left on device" in out.err
    assert "Traceback" not in out.err


def test_main_does_not_suppress_unexpected_exceptions(monkeypatch):
    def raise_bug(**_kwargs):
        raise KeyError("unexpected bug")

    monkeypatch.setattr(pe, "publish_experiment", raise_bug)
    monkeypatch.setattr("sys.argv", ["publish_experiment.py", "experiment_01"])
    try:
        pe.main()
        raise AssertionError("Expected KeyError to propagate")
    except KeyError as exc:
        assert "unexpected bug" in str(exc)


def test_gitignore_excludes_checkpoints_and_staging():
    gitignore_lines = {
        line.strip()
        for line in (pe.REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "*.pt" in gitignore_lines
    assert "outputs/" in gitignore_lines


def test_publish_includes_staged_comparison_csv_under_results(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    # Add a staged comparison CSV and record it under metadata["analysis_artifacts"].
    comp_bytes = b"experiment_id,checkpoint,class_name,mAP50\nexperiment_01,best.pt,cone,0.75\n"
    comp_path = staging_dir / "analysis" / "checkpoint_comparison.csv"
    comp_path.parent.mkdir(parents=True)
    comp_path.write_bytes(comp_bytes)

    orig_meta_text = (staging_dir / "metadata.json").read_text(encoding="utf-8")
    meta = json.loads(orig_meta_text)
    meta["analysis_artifacts"] = {
        "checkpoint_comparison.csv": {
            "filename": "checkpoint_comparison.csv",
            "source_relative_path": "analysis/checkpoint_comparison.csv",
            "size_bytes": len(comp_bytes),
            "sha256": _sha256(comp_bytes),
        }
    }
    updated_meta_text = json.dumps(meta, indent=2) + "\n"
    (staging_dir / "metadata.json").write_text(updated_meta_text, encoding="utf-8")
    orig_results_bytes = (staging_dir / "results.csv").read_bytes()
    orig_args_bytes = (staging_dir / "args.yaml").read_bytes()

    dest_dir, created_files = pe.publish_experiment(
        "experiment_01",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )

    # Confirm exact GitHub layout with comparison CSV placed under results/.
    rel_files = sorted(p.relative_to(dest_dir).as_posix() for p in dest_dir.rglob("*") if p.is_file())
    assert rel_files == [
        "README.md",
        "configs/args.yaml",
        "metadata.json",
        "results/checkpoint_comparison.csv",
        "results/results.csv",
    ]
    assert sorted(p.relative_to(dest_dir).as_posix() for p in created_files) == rel_files
    assert (dest_dir / "results" / "checkpoint_comparison.csv").read_bytes() == comp_bytes
    assert (dest_dir / "results" / "results.csv").read_bytes() == orig_results_bytes
    assert (dest_dir / "configs" / "args.yaml").read_bytes() == orig_args_bytes
    assert list(dest_dir.rglob("*.pt")) == []

    # Confirm published metadata records the published path while staging metadata stays untouched.
    pub_meta = json.loads((dest_dir / "metadata.json").read_text(encoding="utf-8"))
    assert pub_meta["analysis_artifacts"]["checkpoint_comparison.csv"]["published_relative_path"] == "results/checkpoint_comparison.csv"
    assert pub_meta["analysis_artifacts"]["checkpoint_comparison.csv"]["sha256"] == _sha256(comp_bytes)
    assert pub_meta["checkpoints"] == meta["checkpoints"]
    assert pub_meta["artifacts"] == meta["artifacts"]
    assert (staging_dir / "metadata.json").read_text(encoding="utf-8") == updated_meta_text

    # Confirm README documents the comparison artifact factually without inventing conclusions.
    readme = (dest_dir / "README.md").read_text(encoding="utf-8")
    assert "### Analysis Artifacts" in readme
    assert "[results/checkpoint_comparison.csv](results/checkpoint_comparison.csv)" in readme
    assert _sha256(comp_bytes) in readme


def test_publish_rejects_tampered_comparison_csv_and_preserves_existing_record(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    dest_dir, _ = pe.publish_experiment(
        "experiment_01",
        description="Original record",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )

    # Record expected hash for good bytes, then tamper with staged comparison CSV.
    comp_path = staging_dir / "analysis" / "checkpoint_comparison.csv"
    comp_path.parent.mkdir(parents=True)
    comp_path.write_bytes(b"tampered-comparison")
    meta = json.loads((staging_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["analysis_artifacts"] = {
        "checkpoint_comparison.csv": {
            "filename": "checkpoint_comparison.csv",
            "source_relative_path": "analysis/checkpoint_comparison.csv",
            "size_bytes": len(b"expected-comparison"),
            "sha256": _sha256(b"expected-comparison"),
        }
    }
    (staging_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    try:
        pe.publish_experiment(
            "experiment_01",
            description="Should fail",
            staging_root=staging_root,
            experiments_root=experiments_root,
            overwrite=True,
        )
        raise AssertionError("Expected RuntimeError for tampered comparison CSV")
    except RuntimeError as exc:
        assert "checkpoint_comparison.csv" in str(exc)

    assert "Original record" in (dest_dir / "README.md").read_text(encoding="utf-8")
    assert not (dest_dir / "results" / "checkpoint_comparison.csv").exists()


def test_publish_explicit_comparison_csv_records_actual_source_path_and_preserves_metadata(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    # Put a stale staging-relative entry and an unrelated analysis entry in staging metadata.
    other_entry = {"filename": "other_notes.csv", "sha256": "abc123", "size_bytes": 12}
    meta = json.loads((staging_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["custom_note"] = "keep-this-field"
    meta["analysis_artifacts"] = {
        "checkpoint_comparison.csv": {
            "filename": "checkpoint_comparison.csv",
            "source_relative_path": "analysis/checkpoint_comparison.csv",
            "size_bytes": 10,
            "sha256": _sha256(b"old-staged"),
        },
        "other_notes.csv": other_entry,
    }
    orig_staging_meta_text = json.dumps(meta, indent=2) + "\n"
    (staging_dir / "metadata.json").write_text(orig_staging_meta_text, encoding="utf-8")

    # Create an external comparison CSV outside the staging directory.
    external_csv = tmp_path / "external_results" / "checkpoint_comparison.csv"
    external_csv.parent.mkdir(parents=True)
    comp_bytes = b"experiment_id,checkpoint,class_name,mAP50-95\nexperiment_01,best.pt,cone,0.52\n"
    external_csv.write_bytes(comp_bytes)

    dest_dir, _ = pe.publish_experiment(
        "experiment_01",
        staging_root=staging_root,
        experiments_root=experiments_root,
        comparison_csv=external_csv,
    )

    # Published CSV must match the explicit external file exactly.
    published_csv = dest_dir / "results" / "checkpoint_comparison.csv"
    assert published_csv.read_bytes() == comp_bytes

    # Published metadata must record the resolved external source_path and drop stale source_relative_path.
    pub_meta = json.loads((dest_dir / "metadata.json").read_text(encoding="utf-8"))
    comp_entry = pub_meta["analysis_artifacts"]["checkpoint_comparison.csv"]
    assert comp_entry["filename"] == "checkpoint_comparison.csv"
    assert comp_entry["published_relative_path"] == "results/checkpoint_comparison.csv"
    assert comp_entry["source_path"] == str(external_csv.resolve())
    assert "source_relative_path" not in comp_entry
    assert comp_entry["size_bytes"] == len(comp_bytes)
    assert comp_entry["sha256"] == _sha256(comp_bytes)

    # Existing top-level metadata fields and unrelated analysis entries must remain intact.
    assert pub_meta["schema_version"] == meta["schema_version"]
    assert pub_meta["experiment_id"] == meta["experiment_id"]
    assert pub_meta["checkpoints"] == meta["checkpoints"]
    assert pub_meta["artifacts"] == meta["artifacts"]
    assert pub_meta["training_config"] == meta["training_config"]
    assert pub_meta["validation_metrics"] == meta["validation_metrics"]
    assert pub_meta["custom_note"] == "keep-this-field"
    assert pub_meta["analysis_artifacts"]["other_notes.csv"] == other_entry

    # Original staging metadata.json must never be modified.
    assert (staging_dir / "metadata.json").read_text(encoding="utf-8") == orig_staging_meta_text


def test_publish_explicit_comparison_csv_failure_preserves_existing_record(tmp_path):
    staging_root = tmp_path / "staging"
    experiments_root = tmp_path / "experiments"
    staging_dir = _make_staging_dir(staging_root, "experiment_01")

    # Publish an initial valid record that we expect to survive a later failure.
    dest_dir, _ = pe.publish_experiment(
        "experiment_01",
        description="Original valid record",
        staging_root=staging_root,
        experiments_root=experiments_root,
    )
    orig_readme = (dest_dir / "README.md").read_text(encoding="utf-8")
    orig_pub_meta = (dest_dir / "metadata.json").read_text(encoding="utf-8")

    # Case 1: Missing explicit --comparison-csv fails without touching existing record.
    missing_csv = tmp_path / "does_not_exist.csv"
    try:
        pe.publish_experiment(
            "experiment_01",
            description="Should fail",
            staging_root=staging_root,
            experiments_root=experiments_root,
            overwrite=True,
            comparison_csv=missing_csv,
        )
        raise AssertionError("Expected FileNotFoundError for missing explicit comparison CSV")
    except FileNotFoundError as exc:
        assert "does_not_exist.csv" in str(exc)

    assert (dest_dir / "README.md").read_text(encoding="utf-8") == orig_readme
    assert (dest_dir / "metadata.json").read_text(encoding="utf-8") == orig_pub_meta
    assert not (dest_dir / "results" / "checkpoint_comparison.csv").exists()

    # Case 2: Metadata lists comparison CSV, but staged file is missing.
    meta = json.loads((staging_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["analysis_artifacts"] = {
        "checkpoint_comparison.csv": {
            "filename": "checkpoint_comparison.csv",
            "source_relative_path": "analysis/checkpoint_comparison.csv",
            "size_bytes": 12,
            "sha256": _sha256(b"missing-file"),
        }
    }
    (staging_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    try:
        pe.publish_experiment(
            "experiment_01",
            staging_root=staging_root,
            experiments_root=experiments_root,
            overwrite=True,
        )
        raise AssertionError("Expected FileNotFoundError when metadata lists missing comparison CSV")
    except FileNotFoundError as exc:
        assert "checkpoint_comparison.csv" in str(exc)

    assert (dest_dir / "README.md").read_text(encoding="utf-8") == orig_readme
    assert (dest_dir / "metadata.json").read_text(encoding="utf-8") == orig_pub_meta
    assert not list(experiments_root.glob(".experiment_01.tmp-*"))
