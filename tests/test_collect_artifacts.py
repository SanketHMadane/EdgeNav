import json
import math
from pathlib import Path

import scripts.collect_artifacts as ca


def test_fitness_and_map50_95_select_distinct_best_epochs(tmp_path):
    # Epoch 1: mAP50=0.90, mAP50-95=0.50 -> fitness = 0.09 + 0.45 = 0.540
    # Epoch 2: mAP50=0.50, mAP50-95=0.54 -> fitness = 0.05 + 0.486 = 0.536
    # Epoch 3: mAP50=0.80, mAP50-95=0.52 -> fitness = 0.08 + 0.468 = 0.548 (best fitness)
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "                  epoch,      metrics/mAP50(B),       metrics/mAP50-95(B),           val/box_loss\n"
        "                      1,               0.90000,                   0.50000,                1.20000\n"
        "                      2,               0.50000,                   0.54000,                1.10000\n"
        "                      3,               0.80000,                   0.52000,                1.05000\n",
        encoding="utf-8",
    )

    metrics = ca.extract_validation_metrics(csv_path)

    assert metrics["epochs_recorded"] == 3
    by_fitness = metrics["best_epoch_by_fitness"]
    by_map50_95 = metrics["best_epoch_by_map50_95"]
    legacy = metrics["best_epoch"]

    assert by_fitness["selection_criterion"] == "highest_fitness"
    assert by_fitness["selection_metric"] == "fitness"
    assert by_fitness["fitness_formula"] == "0.1 * mAP50 + 0.9 * mAP50-95"
    assert by_fitness["source_columns"] == {
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)",
    }
    assert by_fitness["epoch"] == 3
    assert math.isclose(by_fitness["fitness"], 0.1 * 0.80 + 0.9 * 0.52, rel_tol=1e-12)

    assert by_map50_95["selection_criterion"] == "highest_map50_95"
    assert by_map50_95["selection_metric"] == "metrics/mAP50-95(B)"
    assert by_map50_95["epoch"] == 2
    assert by_map50_95["metrics"]["metrics/mAP50-95(B)"] == 0.54

    # Backward-compatible field keeps prior highest mAP50-95 semantics and keys.
    assert legacy == {
        "selection_metric": "metrics/mAP50-95(B)",
        "epoch": 2,
        "metrics": by_map50_95["metrics"],
        "val_losses": by_map50_95["val_losses"],
    }


def test_invalid_metric_values_are_ignored_safely(tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,NaN,0.95\n"
        "2,inf,0.80\n"
        "3,0.99,-inf\n"
        "4,,0.90\n"
        "5,0.60,0.50\n"
        "6,0.70,0.48\n",
        encoding="utf-8",
    )

    metrics = ca.extract_validation_metrics(csv_path)

    # Epoch 5 fitness = 0.510; Epoch 6 fitness = 0.502. Epochs 1-4 are excluded from fitness.
    assert metrics["best_epoch_by_fitness"]["epoch"] == 5
    assert math.isclose(
        metrics["best_epoch_by_fitness"]["fitness"],
        0.1 * 0.60 + 0.9 * 0.50,
        rel_tol=1e-12,
    )
    # Epoch 1 has valid finite mAP50-95=0.95 even though mAP50 is NaN.
    assert metrics["best_epoch_by_map50_95"]["epoch"] == 1
    assert metrics["best_epoch_by_map50_95"]["metrics"]["metrics/mAP50(B)"] is None
    assert metrics["best_epoch_by_map50_95"]["metrics"]["metrics/mAP50-95(B)"] == 0.95


def test_missing_columns_and_no_mixed_column_pairs(tmp_path):
    # Missing mAP50(B): fitness is None, mAP50-95 selection still works.
    no_map50 = tmp_path / "no_map50.csv"
    no_map50.write_text(
        "epoch,metrics/mAP50-95(B)\n"
        "1,0.40\n"
        "2,0.55\n",
        encoding="utf-8",
    )
    m1 = ca.extract_validation_metrics(no_map50)
    assert m1["best_epoch_by_fitness"] is None
    assert m1["best_epoch_by_map50_95"]["epoch"] == 2
    assert m1["best_epoch"]["epoch"] == 2

    # Only mAP50(B): neither fitness nor mAP50-95 selection should mislabel mAP50.
    only_map50 = tmp_path / "only_map50.csv"
    only_map50.write_text(
        "epoch,metrics/mAP50(B)\n"
        "1,0.75\n",
        encoding="utf-8",
    )
    m2 = ca.extract_validation_metrics(only_map50)
    assert m2["best_epoch_by_fitness"] is None
    assert m2["best_epoch_by_map50_95"] is None
    assert m2["best_epoch"] is None

    # Mixed suffix/non-suffix columns must not be combined for fitness.
    mixed = tmp_path / "mixed.csv"
    mixed.write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95\n"
        "1,0.80,0.50\n",
        encoding="utf-8",
    )
    m3 = ca.extract_validation_metrics(mixed)
    assert m3["best_epoch_by_fitness"] is None
    assert m3["best_epoch_by_map50_95"]["epoch"] == 1
    assert m3["best_epoch_by_map50_95"]["selection_metric"] == "metrics/mAP50-95"


def test_collect_artifacts_records_both_selections_and_preserves_checkpoint_names(tmp_path):
    run_dir = tmp_path / "runs" / "detect" / "experiment_01"
    (run_dir / "weights").mkdir(parents=True)
    (run_dir / "weights" / "best.pt").write_bytes(b"best-weights")
    (run_dir / "weights" / "last.pt").write_bytes(b"last-weights")
    (run_dir / "args.yaml").write_text("task: detect\nepochs: 2\n", encoding="utf-8")
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.90,0.50\n"
        "2,0.50,0.52\n",
        encoding="utf-8",
    )
    output_root = tmp_path / "staging"

    staged_dir = ca.collect_artifacts(
        "experiment_01",
        run_dir=run_dir,
        output_root=output_root,
    )

    assert sorted(p.name for p in staged_dir.iterdir()) == [
        "args.yaml",
        "best.pt",
        "last.pt",
        "metadata.json",
        "results.csv",
    ]
    assert (staged_dir / "best.pt").read_bytes() == b"best-weights"
    assert (staged_dir / "last.pt").read_bytes() == b"last-weights"

    metadata = json.loads((staged_dir / "metadata.json").read_text(encoding="utf-8"))
    vm = metadata["validation_metrics"]
    assert vm["best_epoch_by_fitness"]["epoch"] == 1
    assert vm["best_epoch_by_map50_95"]["epoch"] == 2
    assert vm["best_epoch"]["epoch"] == 2


def test_tie_breaking_selects_earliest_epoch(tmp_path):
    csv_path = tmp_path / "ties.csv"
    csv_path.write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.80,0.50\n"
        "2,0.80,0.50\n",
        encoding="utf-8",
    )

    metrics = ca.extract_validation_metrics(csv_path)
    assert metrics["best_epoch_by_fitness"]["epoch"] == 1
    assert metrics["best_epoch_by_map50_95"]["epoch"] == 1
    assert metrics["best_epoch"]["epoch"] == 1


def test_all_invalid_metrics_and_overflow_return_none(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,NaN,NaN\n"
        "2,inf,-inf\n"
        "3,1e309,1e309\n",
        encoding="utf-8",
    )

    metrics = ca.extract_validation_metrics(csv_path)
    assert metrics["epochs_recorded"] == 3
    assert metrics["best_epoch_by_fitness"] is None
    assert metrics["best_epoch_by_map50_95"] is None
    assert metrics["best_epoch"] is None


def _make_sample_run(run_dir: Path, best: bytes = b"best-v1", last: bytes = b"last-v1") -> Path:
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    (run_dir / "weights" / "best.pt").write_bytes(best)
    (run_dir / "weights" / "last.pt").write_bytes(last)
    (run_dir / "args.yaml").write_text("task: detect\nepochs: 2\n", encoding="utf-8")
    (run_dir / "results.csv").write_text(
        "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.80,0.50\n"
        "2,0.85,0.55\n",
        encoding="utf-8",
    )
    return run_dir


def test_normal_first_time_collection_preserves_source_run(tmp_path):
    run_dir = _make_sample_run(tmp_path / "runs" / "detect" / "experiment_01")
    output_root = tmp_path / "staging"

    staged_dir = ca.collect_artifacts(
        "experiment_01",
        run_dir=run_dir,
        output_root=output_root,
    )

    assert staged_dir == (output_root / "experiment_01").resolve()
    assert sorted(p.name for p in staged_dir.iterdir()) == [
        "args.yaml",
        "best.pt",
        "last.pt",
        "metadata.json",
        "results.csv",
    ]
    assert (staged_dir / "best.pt").read_bytes() == b"best-v1"
    assert (run_dir / "weights" / "best.pt").read_bytes() == b"best-v1"
    assert (run_dir / "weights" / "last.pt").read_bytes() == b"last-v1"


def test_overwrite_existing_valid_staging_directory(tmp_path):
    run_v1 = _make_sample_run(tmp_path / "runs" / "v1", best=b"best-v1", last=b"last-v1")
    run_v2 = _make_sample_run(tmp_path / "runs" / "v2", best=b"best-v2", last=b"last-v2")
    output_root = tmp_path / "staging"

    staged_dir = ca.collect_artifacts("experiment_01", run_dir=run_v1, output_root=output_root)

    try:
        ca.collect_artifacts("experiment_01", run_dir=run_v2, output_root=output_root, overwrite=False)
        raise AssertionError("Expected FileExistsError without overwrite=True")
    except FileExistsError:
        pass
    assert (staged_dir / "best.pt").read_bytes() == b"best-v1"

    ca.collect_artifacts("experiment_01", run_dir=run_v2, output_root=output_root, overwrite=True)
    assert (staged_dir / "best.pt").read_bytes() == b"best-v2"
    assert (staged_dir / "last.pt").read_bytes() == b"last-v2"
    assert (run_v1 / "weights" / "best.pt").read_bytes() == b"best-v1"
    assert (run_v2 / "weights" / "best.pt").read_bytes() == b"best-v2"
    assert [p for p in output_root.iterdir() if p.name.startswith(".experiment_01.")] == []


def test_regular_file_at_staging_destination_raises_not_a_directory(tmp_path):
    run_dir = _make_sample_run(tmp_path / "runs" / "detect" / "experiment_01")
    output_root = tmp_path / "staging"
    output_root.mkdir()
    staging_file = output_root / "experiment_01"
    staging_file.write_text("not a directory", encoding="utf-8")

    for overwrite in (False, True):
        try:
            ca.collect_artifacts(
                "experiment_01",
                run_dir=run_dir,
                output_root=output_root,
                overwrite=overwrite,
            )
            raise AssertionError(f"Expected NotADirectoryError (overwrite={overwrite})")
        except NotADirectoryError as exc:
            assert "not a directory" in str(exc)

    assert staging_file.is_file()
    assert staging_file.read_text(encoding="utf-8") == "not a directory"
    assert list(output_root.iterdir()) == [staging_file]
    assert (run_dir / "weights" / "best.pt").read_bytes() == b"best-v1"


def test_broken_symlink_at_staging_destination_raises_not_a_directory(tmp_path):
    run_dir = _make_sample_run(tmp_path / "runs" / "detect" / "experiment_01")
    output_root = tmp_path / "staging"
    output_root.mkdir()
    broken_link = output_root / "experiment_01"
    missing_target = tmp_path / "does_not_exist"
    broken_link.symlink_to(missing_target)

    for overwrite in (False, True):
        try:
            ca.collect_artifacts(
                "experiment_01",
                run_dir=run_dir,
                output_root=output_root,
                overwrite=overwrite,
            )
            raise AssertionError(f"Expected NotADirectoryError (overwrite={overwrite})")
        except NotADirectoryError as exc:
            assert "broken symlink" in str(exc)

    assert broken_link.is_symlink()
    assert broken_link.readlink() == missing_target
    assert list(output_root.iterdir()) == [broken_link]
    assert (run_dir / "weights" / "best.pt").read_bytes() == b"best-v1"


def test_existing_artifacts_preserved_when_validation_fails(tmp_path):
    good_run = _make_sample_run(tmp_path / "runs" / "good", best=b"good-best", last=b"good-last")
    bad_run = _make_sample_run(tmp_path / "runs" / "bad", best=b"bad-best", last=b"bad-last")
    (bad_run / "weights" / "last.pt").unlink()
    output_root = tmp_path / "staging"

    staged_dir = ca.collect_artifacts("experiment_01", run_dir=good_run, output_root=output_root)

    try:
        ca.collect_artifacts(
            "experiment_01",
            run_dir=bad_run,
            output_root=output_root,
            overwrite=True,
        )
        raise AssertionError("Expected FileNotFoundError for missing last.pt")
    except FileNotFoundError as exc:
        assert "last.pt" in str(exc)

    assert (staged_dir / "best.pt").read_bytes() == b"good-best"
    assert (staged_dir / "last.pt").read_bytes() == b"good-last"
    assert [p for p in output_root.iterdir() if p.name.startswith(".experiment_01.")] == []
    assert (good_run / "weights" / "best.pt").read_bytes() == b"good-best"


def test_symlink_to_valid_directory_overwrite_preserves_target(tmp_path):
    run_dir = _make_sample_run(tmp_path / "runs" / "new", best=b"new-best", last=b"new-last")
    external_target = tmp_path / "external_dir"
    external_target.mkdir()
    keep_file = external_target / "keep.txt"
    keep_file.write_text("do not delete", encoding="utf-8")

    output_root = tmp_path / "staging"
    output_root.mkdir()
    staging_link = output_root / "experiment_01"
    staging_link.symlink_to(external_target)

    staged_dir = ca.collect_artifacts(
        "experiment_01",
        run_dir=run_dir,
        output_root=output_root,
        overwrite=True,
    )

    assert not staged_dir.is_symlink()
    assert (staged_dir / "best.pt").read_bytes() == b"new-best"
    assert keep_file.read_text(encoding="utf-8") == "do not delete"
    assert [p for p in output_root.iterdir() if p.name.startswith(".experiment_01.")] == []


def test_main_success_writes_to_stdout(tmp_path, monkeypatch, capsys):
    run_dir = _make_sample_run(tmp_path / "runs" / "detect" / "experiment_01")
    output_root = tmp_path / "staging"
    monkeypatch.setattr(
        "sys.argv",
        [
            "collect_artifacts.py",
            "experiment_01",
            "--run-dir",
            str(run_dir),
            "--output-root",
            str(output_root),
        ],
    )

    exit_code = ca.main()
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Artifacts collected successfully under:" in captured.out
    assert "metadata.json" in captured.out
    assert captured.err == ""


def test_main_validation_error_writes_to_stderr(tmp_path, monkeypatch, capsys):
    missing_run = tmp_path / "runs" / "missing"
    output_root = tmp_path / "staging"
    monkeypatch.setattr(
        "sys.argv",
        [
            "collect_artifacts.py",
            "experiment_01",
            "--run-dir",
            str(missing_run),
            "--output-root",
            str(output_root),
        ],
    )

    exit_code = ca.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error: Specified run directory does not exist:")


def test_main_oserror_reports_clean_message_to_stderr(tmp_path, monkeypatch, capsys):
    import errno

    output_root = tmp_path / "staging"

    def raise_disk_full(**_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(output_root / "best.pt"))

    monkeypatch.setattr(ca, "collect_artifacts", raise_disk_full)
    monkeypatch.setattr("sys.argv", ["collect_artifacts.py", "experiment_01"])

    exit_code = ca.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Error: Filesystem error" in captured.err
    assert "No space left on device" in captured.err
    assert str(output_root / "best.pt") in captured.err
    assert "Traceback" not in captured.err

    # Also handle an OSError without errno/filename.
    def raise_generic_oserror(**_kwargs):
        raise OSError("Input/output error")

    monkeypatch.setattr(ca, "collect_artifacts", raise_generic_oserror)
    exit_code = ca.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.strip() == "Error: Filesystem error: Input/output error"


def test_main_does_not_suppress_unexpected_exceptions(monkeypatch):
    def raise_bug(**_kwargs):
        raise TypeError("unexpected internal bug")

    monkeypatch.setattr(ca, "collect_artifacts", raise_bug)
    monkeypatch.setattr("sys.argv", ["collect_artifacts.py", "experiment_01"])

    try:
        ca.main()
        raise AssertionError("Expected TypeError to propagate")
    except TypeError as exc:
        assert "unexpected internal bug" in str(exc)


def test_collect_artifacts_includes_optional_comparison_csv_separately(tmp_path):
    import hashlib

    run_dir = _make_sample_run(tmp_path / "runs" / "detect" / "experiment_01")
    results_root = tmp_path / "results"
    comp_csv = results_root / "experiment_01" / "checkpoint_comparison.csv"
    comp_csv.parent.mkdir(parents=True)
    comp_bytes = b"experiment_id,checkpoint,class_name,precision\nexperiment_01,best.pt,cone,0.82\n"
    comp_csv.write_bytes(comp_bytes)
    output_root = tmp_path / "staging"

    staged_dir = ca.collect_artifacts(
        "experiment_01",
        run_dir=run_dir,
        output_root=output_root,
        results_root=results_root,
    )

    # Confirm comparison CSV sits under analysis/ and never overwrites training results.csv.
    staged_comp = staged_dir / "analysis" / "checkpoint_comparison.csv"
    assert staged_comp.read_bytes() == comp_bytes
    assert (staged_dir / "results.csv").read_bytes() == (run_dir / "results.csv").read_bytes()
    assert (staged_dir / "best.pt").read_bytes() == b"best-v1"
    assert (staged_dir / "last.pt").read_bytes() == b"last-v1"
    assert comp_csv.read_bytes() == comp_bytes

    metadata = json.loads((staged_dir / "metadata.json").read_text(encoding="utf-8"))
    entry = metadata["analysis_artifacts"]["checkpoint_comparison.csv"]
    assert entry["source_relative_path"] == "analysis/checkpoint_comparison.csv"
    assert entry["sha256"] == hashlib.sha256(comp_bytes).hexdigest()
    assert entry["size_bytes"] == len(comp_bytes)


def test_collect_artifacts_comparison_csv_validation_and_rollback(tmp_path, monkeypatch):
    import shutil

    good_run = _make_sample_run(tmp_path / "runs" / "good", best=b"good-best", last=b"good-last")
    output_root = tmp_path / "staging"

    # Without comparison CSV, metadata keeps backward-compatible shape (no analysis_artifacts key).
    staged_dir = ca.collect_artifacts("experiment_01", run_dir=good_run, output_root=output_root)
    assert not (staged_dir / "analysis").exists()
    meta_without = json.loads((staged_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "analysis_artifacts" not in meta_without

    # Explicit missing comparison CSV fails and preserves existing staging directory.
    try:
        ca.collect_artifacts(
            "experiment_01",
            run_dir=good_run,
            output_root=output_root,
            overwrite=True,
            comparison_csv=tmp_path / "missing_comparison.csv",
        )
        raise AssertionError("Expected FileNotFoundError for missing explicit comparison CSV")
    except FileNotFoundError as exc:
        assert "comparison CSV" in str(exc)
    assert (staged_dir / "best.pt").read_bytes() == b"good-best"

    # Simulated copy corruption on comparison CSV rejects staging and preserves existing dir.
    comp_csv = tmp_path / "checkpoint_comparison.csv"
    comp_csv.write_bytes(b"col\nval\n")
    real_copy2 = shutil.copy2

    def corrupt_comparison(src, dst, *args, **kwargs):
        out = real_copy2(src, dst, *args, **kwargs)
        if Path(src).name == "checkpoint_comparison.csv":
            Path(dst).write_bytes(b"corrupted-csv")
        return out

    monkeypatch.setattr(ca.shutil, "copy2", corrupt_comparison)
    try:
        ca.collect_artifacts(
            "experiment_01",
            run_dir=good_run,
            output_root=output_root,
            overwrite=True,
            comparison_csv=comp_csv,
        )
        raise AssertionError("Expected RuntimeError for comparison CSV copy mismatch")
    except RuntimeError as exc:
        assert "checkpoint_comparison.csv" in str(exc)
    assert (staged_dir / "best.pt").read_bytes() == b"good-best"
    assert not (staged_dir / "analysis").exists()



