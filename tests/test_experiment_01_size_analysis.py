"""Unit tests for Experiment 01 cone scale binning, matching, and summary outputs."""

import csv
import math
import sys
from pathlib import Path

import pytest

from scripts import experiment_01_size_analysis as sa


def _make_cone(height_px, area_px, status, iou=float("nan")):
    """Build one synthetic ground-truth cone row matching object_results.csv schema."""
    return {
        "image": "img.jpg",
        "class_id": 0,
        "class_name": "cone",
        "status": status,
        "best_matching_iou": iou,
        "matching_prediction_confidence": 0.5 if status != "miss" else float("nan"),
        "width_px": area_px / height_px,
        "height_px": height_px,
        "area_px": area_px,
        "aspect_ratio": (area_px / height_px) / height_px,
    }


def test_build_distribution_bins_quartiles_and_boundary_assignment():
    # Values chosen so Q1=20, Q2=40, Q3=60, min=10, max=80 are exact.
    values = [10, 20, 30, 40, 50, 60, 70, 80]
    bins = sa.build_distribution_bins(values, num_bins=4, unit="px")

    assert len(bins) == 4
    assert [b["label"].split(":")[0] for b in bins] == ["Q1", "Q2", "Q3", "Q4"]
    assert [b["upper_inclusive"] for b in bins] == [False, False, False, True]

    # Exact interior edges go to the upper bin ([low, high)); max stays in Q4 ([low, high]).
    assert sa.assign_bin(bins[0]["lower"], bins) == 0
    assert sa.assign_bin(bins[1]["lower"], bins) == 1
    assert sa.assign_bin(bins[2]["lower"], bins) == 2
    assert sa.assign_bin(bins[3]["lower"], bins) == 3
    assert sa.assign_bin(80.0, bins) == 3

    # Out-of-range values must fail explicitly instead of falling silently into a bin.
    with pytest.raises(ValueError, match="does not fall inside"):
        sa.assign_bin(9.99, bins)
    with pytest.raises(ValueError, match="does not fall inside"):
        sa.assign_bin(80.01, bins)


def test_build_distribution_bins_collapses_ties_and_handles_identical_values():
    # Tied values force duplicate quantile cut points that must collapse cleanly.
    tied = [10, 20, 20, 20, 20, 20, 50, 100]
    bins = sa.build_distribution_bins(tied, num_bins=4, unit="px")
    assert len(bins) < 4
    # Because quartiles collapsed, labels must use B1..Bn rather than claiming Q1..Q4.
    assert all(b["label"].startswith("B") for b in bins)
    for b in bins:
        assert b["lower"] < b["upper"]
    # Every value must still map to exactly one valid bin.
    for val in tied:
        idx = sa.assign_bin(val, bins)
        assert 0 <= idx < len(bins)

    # All-identical measurements collapse into a single closed bin covering every cone.
    identical = [42.0, 42.0, 42.0]
    single = sa.build_distribution_bins(identical, num_bins=4, unit="px")
    assert len(single) == 1
    assert single[0]["upper_inclusive"] is True
    assert sa.assign_bin(42.0, single) == 0


def test_build_distribution_bins_increases_precision_for_close_edges():
    values = [10.01, 10.02, 10.03, 10.04, 10.05]
    bins = sa.build_distribution_bins(values, num_bins=4, unit="px")
    labels = [b["label"] for b in bins]
    assert len(set(labels)) == len(bins)
    assert "10.01" in labels[0]


def test_build_distribution_bins_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="num_bins"):
        sa.build_distribution_bins([1, 2, 3], num_bins=1)
    with pytest.raises(ValueError, match="empty"):
        sa.build_distribution_bins([])
    with pytest.raises(ValueError, match="finite"):
        sa.build_distribution_bins([1.0, float("nan"), 3.0])


def test_match_objects_and_categories_preserve_existing_thresholds():
    # Three cone GT boxes and three cone predictions spanning matched, partial, and miss.
    gt = [
        {"class_id": 0, "box": [0, 0, 10, 10]},       # matched: exact overlap (IoU = 1.0)
        {"class_id": 0, "box": [100, 0, 110, 10]},    # partial_localization: IoU = 1/3 (~0.333)
        {"class_id": 0, "box": [200, 0, 210, 10]},    # miss: no close prediction
        {"class_id": 1, "box": [300, 0, 310, 10]},    # stop_sign GT ignored by cone prediction
    ]
    preds = [
        {"class_id": 0, "box": [0, 0, 10, 10], "confidence": 0.9},
        {"class_id": 0, "box": [105, 0, 115, 10], "confidence": 0.4},   # intersection=50, union=150 -> IoU=1/3
        {"class_id": 0, "box": [300, 0, 310, 10], "confidence": 0.8},   # wrong class vs stop_sign GT
    ]

    matches, unmatched_gt, unmatched_pred = sa.match_objects(gt, preds, sa.IOU_THRESHOLD)
    assert set(matches.keys()) == {0, 1}
    assert unmatched_gt == {2, 3}
    assert unmatched_pred == {2}

    # Verify status thresholds: matched >= 0.50, partial in [0.20, 0.50), else miss.
    assert matches[0][1] == pytest.approx(1.0)
    assert matches[0][1] >= sa.GOOD_IOU_THRESHOLD
    assert matches[1][1] == pytest.approx(1.0 / 3.0)
    assert sa.IOU_THRESHOLD <= matches[1][1] < sa.GOOD_IOU_THRESHOLD


def test_summarize_cone_scale_bins_metrics_counts_and_iou_separation():
    # 8 cones spanning clear height and area ranges with mixed outcomes.
    cones = [
        _make_cone(10, 100, "miss", float("nan")),
        _make_cone(15, 150, "partial_localization", 0.30),
        _make_cone(25, 400, "matched", 0.60),
        _make_cone(35, 600, "matched", 0.80),
        _make_cone(45, 900, "partial_localization", 0.40),
        _make_cone(55, 1200, "miss", 0.12),
        _make_cone(70, 2000, "matched", 0.70),
        _make_cone(90, 3000, "matched", 0.90),
    ]

    height_bins = sa.summarize_cone_scale_bins(cones, measurement="height_px", num_bins=4)
    area_bins = sa.summarize_cone_scale_bins(cones, measurement="area_px", num_bins=4)

    # Every cone must be counted exactly once across both height and area bins.
    assert sum(row["gt_count"] for row in height_bins) == len(cones)
    assert sum(row["gt_count"] for row in area_bins) == len(cones)

    # Bin 0 (10, 15): 1 miss + 1 partial_localization, 0 matched.
    b0 = height_bins[0]
    assert b0["gt_count"] == 2
    assert b0["matched_count"] == 0
    assert b0["partial_localization_count"] == 1
    assert b0["miss_count"] == 1
    assert b0["detected_count"] == 1
    assert b0["recall"] == pytest.approx(0.5)
    assert b0["strict_recall_iou50"] == pytest.approx(0.0)
    assert b0["detection_failure_rate"] == pytest.approx(0.5)
    assert b0["localization_failure_rate"] == pytest.approx(0.5)
    assert b0["localization_failure_among_detected"] == pytest.approx(1.0)
    assert b0["matched_mean_iou"] is None
    assert b0["matched_median_iou"] is None
    assert b0["partial_mean_iou"] == pytest.approx(0.30)
    assert b0["detected_mean_iou"] == pytest.approx(0.30)

    # Bin 1 (25, 35): 2 matched (IoU 0.60, 0.80).
    b1 = height_bins[1]
    assert b1["matched_count"] == 2
    assert b1["recall"] == pytest.approx(1.0)
    assert b1["matched_mean_iou"] == pytest.approx(0.70)
    assert b1["matched_median_iou"] == pytest.approx(0.70)
    assert b1["localization_failure_rate"] == pytest.approx(0.0)

    # Bin 3 (70, 90): 2 matched (IoU 0.70, 0.90).
    b3 = height_bins[3]
    assert b3["matched_mean_iou"] == pytest.approx(0.80)
    assert b3["matched_median_iou"] == pytest.approx(0.80)


def test_verify_cone_counts_detects_inconsistent_totals():
    good_row = {
        "bin_label": "Q1",
        "gt_count": 3,
        "matched_count": 1,
        "partial_localization_count": 1,
        "miss_count": 1,
        "detected_count": 2,
    }
    sa.verify_cone_counts([good_row], expected_total=3)

    bad_category = dict(good_row, miss_count=2)
    with pytest.raises(ValueError, match="Category count mismatch"):
        sa.verify_cone_counts([bad_category], expected_total=3)

    bad_detected = dict(good_row, detected_count=3)
    with pytest.raises(ValueError, match="Detected count mismatch"):
        sa.verify_cone_counts([bad_detected], expected_total=3)

    with pytest.raises(ValueError, match="total mismatch"):
        sa.verify_cone_counts([good_row], expected_total=4)


def test_analyze_cone_objects_and_cli_from_object_results(tmp_path, monkeypatch, capsys):
    # Mix cone rows with stop_sign and person rows; only cones should enter cone scale bins.
    object_csv = tmp_path / "object_results.csv"
    rows = [
        _make_cone(12, 144, "miss", ""),
        _make_cone(18, 288, "partial_localization", 0.35),
        _make_cone(30, 750, "matched", 0.65),
        _make_cone(42, 1200, "matched", 0.85),
        _make_cone(58, 2100, "partial_localization", 0.45),
        _make_cone(80, 4000, "miss", 0.10),
        {
            "image": "img2.jpg",
            "class_id": 1,
            "class_name": "stop_sign",
            "status": "matched",
            "best_matching_iou": 0.92,
            "matching_prediction_confidence": 0.95,
            "width_px": 100,
            "height_px": 100,
            "area_px": 10000,
            "aspect_ratio": 1.0,
        },
        {
            "image": "img3.jpg",
            "class_id": 2,
            "class_name": "person",
            "status": "miss",
            "best_matching_iou": float("nan"),
            "matching_prediction_confidence": float("nan"),
            "width_px": 50,
            "height_px": 120,
            "area_px": 6000,
            "aspect_ratio": 50 / 120,
        },
    ]
    fieldnames = list(rows[0].keys())
    with object_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    output_dir = tmp_path / "results_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment_01_size_analysis.py",
            "--object-results",
            str(object_csv),
            "--output",
            str(output_dir),
            "--num-bins",
            "4",
        ],
    )
    sa.main()
    captured = capsys.readouterr()
    assert "Cone GT objects analyzed: 6" in captured.out

    # Verify all machine-readable CSV outputs and concise Markdown summary exist.
    dist_csv = output_dir / "cone_scale_distribution.csv"
    height_csv = output_dir / "cone_scale_bins_height.csv"
    area_csv = output_dir / "cone_scale_bins_area.csv"
    summary_md = output_dir / "cone_size_analysis_summary.md"
    assert dist_csv.is_file()
    assert height_csv.is_file()
    assert area_csv.is_file()
    assert summary_md.is_file()

    # Check CSV counts match exactly 6 ground-truth cones (stop_sign and person excluded).
    with height_csv.open("r", encoding="utf-8", newline="") as handle:
        height_rows = list(csv.DictReader(handle))
    with area_csv.open("r", encoding="utf-8", newline="") as handle:
        area_rows = list(csv.DictReader(handle))
    assert sum(int(r["gt_count"]) for r in height_rows) == 6
    assert sum(int(r["gt_count"]) for r in area_rows) == 6
    assert all(r["conf_threshold"] == "0.050000" for r in height_rows)
    assert all(r["iou_match_threshold"] == "0.200000" for r in height_rows)
    assert all(r["good_iou_threshold"] == "0.500000" for r in height_rows)

    # Confirm summary documents thresholds, separation, count check, and non-causal caveats.
    summary_text = summary_md.read_text(encoding="utf-8")
    assert "0.050" in summary_text
    assert "0.200" in summary_text
    assert "0.50" in summary_text
    assert "Correlation is not causation" in summary_text
    assert "matches `6`" in summary_text
    assert "low sample count (<30 cones)" in summary_text


def test_load_object_results_csv_rejects_missing_file_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        sa.load_object_results_csv(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("class_id,status\n0,matched\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required column"):
        sa.load_object_results_csv(bad_csv)
