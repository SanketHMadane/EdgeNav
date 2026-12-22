import csv
import errno
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import scripts.compare_checkpoints as cc


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest for fake checkpoint bytes."""
    return hashlib.sha256(data).hexdigest()


def _make_fake_dataset_and_data_yaml(
    tmp_path: Path,
    experiment_id: str = "experiment_01",
    *,
    best_bytes: bytes = b"fake-best-weights",
    last_bytes: bytes = b"fake-last-weights",
    include_metadata: bool = True,
) -> tuple[Path, Path, Path]:
    """Create a temporary artifact dataset folder and validation data.yaml."""
    dataset_dir = tmp_path / "artifact_dataset"
    exp_dir = dataset_dir / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "best.pt").write_bytes(best_bytes)
    (exp_dir / "last.pt").write_bytes(last_bytes)

    if include_metadata:
        metadata = {
            "schema_version": 1,
            "experiment_id": experiment_id,
            "checkpoints": {
                "best.pt": {"sha256": _sha256(best_bytes)},
                "last.pt": {"sha256": _sha256(last_bytes)},
            },
        }
        (exp_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        "path: .\ntrain: train/images\nval: val/images\nnames:\n  0: cone\n  1: stop_sign\n  2: person\n",
        encoding="utf-8",
    )
    output_csv = tmp_path / "results" / "experiment_01" / "checkpoint_comparison.csv"
    return dataset_dir, data_yaml, output_csv


class FakeBoxMetrics:
    """Minimal stand-in for Ultralytics DetMetrics.box."""

    def __init__(self, overall, per_class, *, use_class_result=True):
        self.mp, self.mr, self.map50, self.map = overall
        self.ap_class_index = [entry[0] for entry in per_class]
        self._rows = [entry[1:] for entry in per_class]
        self.p = [row[0] for row in self._rows]
        self.r = [row[1] for row in self._rows]
        self.ap50 = [row[2] for row in self._rows]
        self.ap = [row[3] for row in self._rows]
        if use_class_result:
            self.class_result = lambda idx: self._rows[idx]


def _make_fake_model_loader(metrics_by_name, val_calls, *, use_class_result=True):
    """Build a fake YOLO loader that records every val() call without using torch."""

    def loader(checkpoint_path: Path):
        overall, per_class = metrics_by_name[checkpoint_path.name]

        class FakeModel:
            names = {0: "cone", 1: "stop_sign", 2: "person"}

            def train(self, **_kwargs):
                raise AssertionError("compare_checkpoints must never call model.train()")

            def val(self, **kwargs):
                val_calls.append((checkpoint_path.name, kwargs))
                return SimpleNamespace(
                    box=FakeBoxMetrics(overall, per_class, use_class_result=use_class_result)
                )

        return FakeModel()

    return loader


def test_compare_checkpoints_uses_identical_settings_writes_csv_and_highlights_cone(tmp_path):
    dataset_dir, data_yaml, output_csv = _make_fake_dataset_and_data_yaml(tmp_path)
    val_calls: list[tuple[str, dict]] = []
    metrics_by_name = {
        "best.pt": (
            (0.874, 0.792, 0.842, 0.599),
            [
                (0, 0.820, 0.700, 0.750, 0.450),  # cone
                (1, 0.920, 0.860, 0.910, 0.700),  # stop_sign
                (2, 0.882, 0.816, 0.866, 0.647),  # person
            ],
        ),
        "last.pt": (
            (0.877, 0.790, 0.844, 0.598),
            [
                (0, 0.835, 0.690, 0.760, 0.445),  # cone (P/mAP50 higher, R/mAP50-95 lower)
                (1, 0.918, 0.862, 0.912, 0.701),  # stop_sign
                (2, 0.878, 0.818, 0.860, 0.648),  # person
            ],
        ),
    }

    result = cc.compare_checkpoints(
        experiment_id="experiment_01",
        dataset_dir=dataset_dir,
        data_yaml=data_yaml,
        output_csv=output_csv,
        imgsz=640,
        conf=0.001,
        iou=0.70,
        batch=16,
        device="cpu",
        model_loader=_make_fake_model_loader(metrics_by_name, val_calls),
    )

    # Confirm both checkpoints were evaluated with identical read-only settings.
    assert [name for name, _ in val_calls] == ["best.pt", "last.pt"]
    best_kwargs, last_kwargs = val_calls[0][1], val_calls[1][1]
    for key in ("data", "split", "imgsz", "conf", "iou", "batch", "device", "plots", "save_json", "save_txt"):
        assert best_kwargs[key] == last_kwargs[key]
    assert best_kwargs["imgsz"] == 640
    assert best_kwargs["conf"] == 0.001
    assert best_kwargs["iou"] == 0.70
    assert best_kwargs["split"] == "val"
    assert best_kwargs["plots"] is False
    assert best_kwargs["save_json"] is False
    assert best_kwargs["save_txt"] is False

    # Confirm CSV structure: 4 scopes (all, cone, stop_sign, person) x 3 rows (best, last, delta).
    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert tuple(rows[0].keys()) == cc.CSV_COLUMNS

    cone_best = next(r for r in rows if r["checkpoint"] == "best.pt" and r["class_name"] == "cone")
    cone_last = next(r for r in rows if r["checkpoint"] == "last.pt" and r["class_name"] == "cone")
    cone_delta = next(r for r in rows if r["checkpoint"] == "delta_last_minus_best" and r["class_name"] == "cone")
    assert float(cone_best["precision"]) == 0.82
    assert float(cone_last["precision"]) == 0.835
    assert float(cone_delta["precision"]) == 0.015
    assert float(cone_delta["recall"]) == -0.01
    assert cone_delta["imgsz"] == "640"
    assert cone_delta["conf_threshold"] == "0.001"
    assert cone_delta["iou_threshold"] == "0.7"

    # Confirm readable report highlights cone performance changes accurately.
    report = cc.format_comparison_report(result)
    assert "CHECKPOINT COMPARISON — experiment_01" in report
    assert "Conf threshold  : 0.001" in report
    assert "IoU threshold   : 0.7" in report
    assert "Cone Performance Highlight (last.pt vs best.pt):" in report
    assert "higher in last.pt" in report
    assert "higher in best.pt" in report

    # Confirm neither checkpoint was modified.
    assert (dataset_dir / "experiment_01" / "best.pt").read_bytes() == b"fake-best-weights"
    assert (dataset_dir / "experiment_01" / "last.pt").read_bytes() == b"fake-last-weights"


def test_explicit_checkpoint_paths_and_array_fallback(tmp_path):
    _, data_yaml, output_csv = _make_fake_dataset_and_data_yaml(tmp_path, include_metadata=False)
    best_path = tmp_path / "custom_best.pt"
    last_path = tmp_path / "custom_last.pt"
    best_path.write_bytes(b"custom-best")
    last_path.write_bytes(b"custom-last")

    val_calls: list[tuple[str, dict]] = []
    metrics_by_name = {
        "custom_best.pt": ((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]),
        "custom_last.pt": ((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]),
    }

    result = cc.compare_checkpoints(
        experiment_id="experiment_01",
        best_checkpoint=best_path,
        last_checkpoint=last_path,
        data_yaml=data_yaml,
        output_csv=output_csv,
        model_loader=_make_fake_model_loader(metrics_by_name, val_calls, use_class_result=False),
    )

    assert result["checkpoint_paths"]["best.pt"] == best_path.resolve()
    assert result["checkpoint_paths"]["last.pt"] == last_path.resolve()
    assert "tied" in cc.format_comparison_report(result)


def test_metadata_hash_mismatch_and_post_eval_mutation_fail(tmp_path):
    dataset_dir, data_yaml, output_csv = _make_fake_dataset_and_data_yaml(tmp_path)

    # Case 1: checkpoint differs from hash recorded in metadata.json before evaluation.
    (dataset_dir / "experiment_01" / "best.pt").write_bytes(b"corrupted-best")
    try:
        cc.compare_checkpoints(
            experiment_id="experiment_01",
            dataset_dir=dataset_dir,
            data_yaml=data_yaml,
            output_csv=output_csv,
            model_loader=lambda _p: (_ for _ in ()).throw(AssertionError("Should fail before loading model")),
        )
        raise AssertionError("Expected RuntimeError for metadata SHA-256 mismatch")
    except RuntimeError as exc:
        assert "integrity check failed" in str(exc).lower()

    # Case 2: checkpoint mutated during evaluation is detected immediately.
    dataset_dir2, data_yaml2, output_csv2 = _make_fake_dataset_and_data_yaml(tmp_path / "case2")

    def mutating_loader(checkpoint_path: Path):
        class FakeModel:
            names = {0: "cone"}

            def val(self, **_kwargs):
                if checkpoint_path.name == "last.pt":
                    checkpoint_path.write_bytes(b"unexpectedly-mutated")
                return SimpleNamespace(box=FakeBoxMetrics((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]))

        return FakeModel()

    try:
        cc.compare_checkpoints(
            experiment_id="experiment_01",
            dataset_dir=dataset_dir2,
            data_yaml=data_yaml2,
            output_csv=output_csv2,
            model_loader=mutating_loader,
        )
        raise AssertionError("Expected RuntimeError for post-eval checkpoint mutation")
    except RuntimeError as exc:
        assert "changed during evaluation" in str(exc)
    assert not output_csv2.exists()


def test_validation_errors_for_bad_settings_and_missing_inputs(tmp_path):
    dataset_dir, data_yaml, output_csv = _make_fake_dataset_and_data_yaml(tmp_path)

    for bad_kwargs in (
        {"imgsz": 0},
        {"conf": -0.1},
        {"conf": 1.1},
        {"iou": float("nan")},
        {"iou": 1.5},
        {"batch": 0},
        {"experiment_id": "../escape"},
    ):
        try:
            cc.compare_checkpoints(
                dataset_dir=dataset_dir,
                data_yaml=data_yaml,
                output_csv=output_csv,
                **bad_kwargs,
            )
            raise AssertionError(f"Expected ValueError for {bad_kwargs}")
        except ValueError:
            pass

    # Missing data.yaml.
    try:
        cc.compare_checkpoints(
            dataset_dir=dataset_dir,
            data_yaml=tmp_path / "missing.yaml",
            output_csv=output_csv,
        )
        raise AssertionError("Expected FileNotFoundError for missing data.yaml")
    except FileNotFoundError as exc:
        assert "does not exist" in str(exc)

    # Missing last.pt in dataset folder.
    (dataset_dir / "experiment_01" / "last.pt").unlink()
    try:
        cc.compare_checkpoints(
            dataset_dir=dataset_dir,
            data_yaml=data_yaml,
            output_csv=output_csv,
        )
        raise AssertionError("Expected FileNotFoundError for missing last.pt")
    except FileNotFoundError as exc:
        assert "last.pt" in str(exc)


def test_mismatched_class_sets_and_non_finite_metrics_fail(tmp_path):
    dataset_dir, data_yaml, output_csv = _make_fake_dataset_and_data_yaml(tmp_path)
    val_calls: list[tuple[str, dict]] = []

    mismatched = {
        "best.pt": ((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]),
        "last.pt": ((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5), (1, 0.9, 0.8, 0.85, 0.6)]),
    }
    try:
        cc.compare_checkpoints(
            dataset_dir=dataset_dir,
            data_yaml=data_yaml,
            output_csv=output_csv,
            model_loader=_make_fake_model_loader(mismatched, val_calls),
        )
        raise AssertionError("Expected RuntimeError for mismatched class sets")
    except RuntimeError as exc:
        assert "different class sets" in str(exc)

    non_finite = {
        "best.pt": ((0.8, float("nan"), 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]),
        "last.pt": ((0.8, 0.7, 0.75, 0.5), [(0, 0.8, 0.7, 0.75, 0.5)]),
    }
    try:
        cc.compare_checkpoints(
            dataset_dir=dataset_dir,
            data_yaml=data_yaml,
            output_csv=output_csv,
            model_loader=_make_fake_model_loader(non_finite, val_calls),
        )
        raise AssertionError("Expected RuntimeError for NaN metric")
    except RuntimeError as exc:
        assert "not finite" in str(exc)


def test_no_hardcoded_kaggle_working_paths():
    source_text = Path(cc.__file__).read_text(encoding="utf-8")
    assert "/kaggle/working" not in source_text


def test_main_routes_errors_to_stderr_and_handles_oserror(monkeypatch, capsys):
    def raise_oserror(**_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", "/tmp/checkpoint_comparison.csv")

    monkeypatch.setattr(cc, "compare_checkpoints", raise_oserror)
    monkeypatch.setattr("sys.argv", ["compare_checkpoints.py"])
    exit_code = cc.main()
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Error: Filesystem error" in captured.err
    assert "No space left on device" in captured.err
    assert "Traceback" not in captured.err
