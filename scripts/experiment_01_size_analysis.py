"""Experiment 01: class-wise and cone-focused object-size analysis of detection failures.

Matching is greedy, class-specific, and one-to-one. Predictions are first
filtered at CONF_THRESHOLD (0.05). Candidate pairs are sorted by IoU descending
and accepted at IOU_THRESHOLD (0.20).
- "matched": accepted pair with IoU >= GOOD_IOU_THRESHOLD (0.50).
- "partial_localization": accepted pair with 0.20 <= IoU < 0.50 (localization failure).
- "miss": GT object with no accepted pair at IoU >= 0.20 (detection failure).

Recall counts both matched and partial_localization objects as detected:
  recall = (matched + partial_localization) / gt_count

Unmatched predictions are false positives and are reported separately from GT
miss-rate metrics.

For class-wide backward compatibility, fixed pixel bins are retained for
height_summary.csv and area_summary.csv:
- Height: <20, 20-40, 40-80, 80-160, >=160 px
- Area: <400, 400-1600, 1600-6400, 6400-25600, >=25600 px^2

For cone-focused diagnostics, distribution-derived quantile bins (default:
4 quartiles — Q1, Q2, Q3, Q4) are computed directly from the validation cone
bounding-box height and area distributions. Duplicate quantile cut points are
collapsed automatically, every ground-truth cone is placed into exactly one bin,
and bin-level count invariants are asserted before writing outputs.
"""

import argparse
import csv
import math
import statistics
from pathlib import Path


CLASS_NAMES = {0: "cone", 1: "stop_sign", 2: "person"}
CONE_CLASS_ID = 0
CONE_CLASS_NAME = CLASS_NAMES[CONE_CLASS_ID]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGE_SIZE = 640
CONF_THRESHOLD = 0.05
IOU_THRESHOLD = 0.20
GOOD_IOU_THRESHOLD = 0.50
DEFAULT_NUM_BINS = 4

HEIGHT_EDGES = [0, 20, 40, 80, 160, float("inf")]
HEIGHT_LABELS = ["<20 px", "20–40 px", "40–80 px", "80–160 px", "≥160 px"]
AREA_EDGES = [0, 400, 1600, 6400, 25600, float("inf")]
AREA_LABELS = ["<400", "400–1,600", "1,600–6,400", "6,400–25,600", "≥25,600"]
ASPECT_EDGES = [0, 0.5, 0.75, 1.0, 1.5, 2.0, float("inf")]
ASPECT_LABELS = ["<0.5", "0.5–0.75", "0.75–1.0", "1.0–1.5", "1.5–2.0", "≥2.0"]

# Output schema for cone distribution-derived scale bin CSV files.
CONE_BIN_COLUMNS = [
    "measurement",
    "bin_index",
    "bin_label",
    "bin_lower",
    "bin_upper",
    "upper_inclusive",
    "observed_min",
    "observed_max",
    "gt_count",
    "share_of_gt_cones",
    "matched_count",
    "partial_localization_count",
    "miss_count",
    "detected_count",
    "recall",
    "strict_recall_iou50",
    "miss_rate",
    "detection_failure_rate",
    "localization_failure_rate",
    "localization_failure_among_detected",
    "matched_mean_iou",
    "matched_median_iou",
    "detected_mean_iou",
    "detected_median_iou",
    "partial_mean_iou",
    "partial_median_iou",
    "mean_height_px",
    "median_height_px",
    "mean_area_px",
    "median_area_px",
    "conf_threshold",
    "iou_match_threshold",
    "good_iou_threshold",
]

CONE_DISTRIBUTION_COLUMNS = [
    "measurement",
    "count",
    "min",
    "p10",
    "q1",
    "median",
    "q3",
    "p90",
    "max",
    "mean",
    "std",
]


def calculate_iou(box_a, box_b):
    """IoU for pixel-coordinate boxes in xyxy format."""
    x1, y1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x2, y2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def load_ground_truth(label_path, width, height, image_name):
    """Load normalized YOLO labels; fail explicitly on malformed annotations."""
    objects = []
    if not label_path.exists():
        return objects
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed annotation {label_path}:{line_number}: expected 5 fields")
        try:
            class_id = int(parts[0])
            xc, yc, box_w, box_h = map(float, parts[1:])
        except ValueError as exc:
            raise ValueError(f"Malformed annotation {label_path}:{line_number}: non-numeric value") from exc
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Invalid class ID {class_id} at {label_path}:{line_number}")
        if not all(math.isfinite(value) for value in (xc, yc, box_w, box_h)):
            raise ValueError(f"Non-finite box at {label_path}:{line_number}")
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < box_w <= 1 and 0 < box_h <= 1):
            raise ValueError(f"Invalid normalized box at {label_path}:{line_number}")
        if xc - box_w / 2 < 0 or xc + box_w / 2 > 1 or yc - box_h / 2 < 0 or yc + box_h / 2 > 1:
            raise ValueError(f"Bounding box extends outside image at {label_path}:{line_number}")
        x1, y1 = (xc - box_w / 2) * width, (yc - box_h / 2) * height
        x2, y2 = (xc + box_w / 2) * width, (yc + box_h / 2) * height
        objects.append({"image": image_name, "class_id": class_id, "box": [x1, y1, x2, y2]})
    return objects


def match_objects(gt_objects, predictions, iou_threshold):
    """Greedy class-specific one-to-one matching; return matches and unmatched indices."""
    candidates = []
    for gi, gt in enumerate(gt_objects):
        for pi, pred in enumerate(predictions):
            if gt["class_id"] == pred["class_id"]:
                candidates.append((calculate_iou(gt["box"], pred["box"]), gi, pi))
    candidates.sort(key=lambda item: item[0], reverse=True)
    used_gt, used_pred, matches = set(), set(), {}
    for iou, gi, pi in candidates:
        if iou < iou_threshold:
            break
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches[gi] = (pi, iou)
    return matches, set(range(len(gt_objects))) - used_gt, set(range(len(predictions))) - used_pred


def best_same_class_ious(gt_objects, predictions):
    """Return each GT object's best same-class IoU and prediction confidence."""
    best = {}
    for gt_index, gt in enumerate(gt_objects):
        candidates = [
            (calculate_iou(gt["box"], pred["box"]), pred["confidence"])
            for pred in predictions
            if pred["class_id"] == gt["class_id"]
        ]
        best[gt_index] = max(candidates, key=lambda item: item[0]) if candidates else (float("nan"), float("nan"))
    return best


def _require_finite_float(value, field_name):
    """Convert a value to float and reject NaN, infinity, or non-numeric entries."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a numeric value for '{field_name}', got {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Expected a finite value for '{field_name}', got {value!r}")
    return numeric


def compute_quantile(sorted_values, q):
    """Compute a linear-interpolation quantile from a non-empty sorted sequence."""
    if not sorted_values:
        raise ValueError("Cannot compute a quantile of an empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    position = q * (len(sorted_values) - 1)
    low_index = math.floor(position)
    high_index = math.ceil(position)
    weight = position - low_index
    return sorted_values[low_index] + (sorted_values[high_index] - sorted_values[low_index]) * weight


def compute_distribution_stats(values, measurement):
    """Compute summary distribution statistics for a cone bounding-box measurement."""
    numeric_values = sorted(_require_finite_float(v, measurement) for v in values)
    if not numeric_values:
        raise ValueError(f"No values available to summarize '{measurement}'")
    count = len(numeric_values)
    # Use sample std when >= 2 objects exist (matches pandas Series.std()).
    std_value = statistics.stdev(numeric_values) if count >= 2 else 0.0
    return {
        "measurement": measurement,
        "count": count,
        "min": numeric_values[0],
        "p10": compute_quantile(numeric_values, 0.10),
        "q1": compute_quantile(numeric_values, 0.25),
        "median": compute_quantile(numeric_values, 0.50),
        "q3": compute_quantile(numeric_values, 0.75),
        "p90": compute_quantile(numeric_values, 0.90),
        "max": numeric_values[-1],
        "mean": statistics.fmean(numeric_values),
        "std": std_value,
    }


def _format_edge_value(value, decimals=1):
    """Format a numeric bin edge with readable thousands separators."""
    return f"{value:,.{decimals}f}"


def build_distribution_bins(values, num_bins=DEFAULT_NUM_BINS, unit="px"):
    """Derive non-overlapping quantile bins directly from the observed distribution.

    Bins partition [min, max] seamlessly:
    - All bins except the last are half-open: [lower, upper).
    - The last bin is closed: [lower, upper] so the maximum value is always included.
    Duplicate quantile cut points are collapsed automatically so no empty/zero-width
    intervals are produced.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    sorted_values = sorted(_require_finite_float(v, "size_value") for v in values)
    if not sorted_values:
        raise ValueError("Cannot build size bins from an empty sequence")

    min_val, max_val = sorted_values[0], sorted_values[-1]
    # Handle degenerate case where every object has the exact same measurement.
    if min_val == max_val:
        val_text = _format_edge_value(min_val, decimals=1)
        return [
            {
                "bin_index": 0,
                "lower": min_val,
                "upper": max_val,
                "upper_inclusive": True,
                "label": f"All: {val_text} {unit}".strip(),
            }
        ]

    # Collect strictly increasing interior quantile boundaries between min and max.
    interior_edges = []
    for step in range(1, num_bins):
        edge = compute_quantile(sorted_values, step / num_bins)
        if edge <= min_val or edge >= max_val:
            continue
        if not interior_edges or edge > interior_edges[-1]:
            interior_edges.append(edge)

    edges = [min_val, *interior_edges, max_val]
    bin_count = len(edges) - 1
    # Only use Q1..Q4 labels when we truly have 4 uncollapsed quartile bins.
    prefix = "Q" if (num_bins == 4 and bin_count == 4) else "B"

    # Increase decimal precision if needed so distinct edges never display identically.
    decimals = 1
    while decimals < 4:
        formatted = [f"{edge:,.{decimals}f}" for edge in edges]
        if len(set(formatted)) == len(edges):
            break
        decimals += 1
    else:
        formatted = [f"{edge:,.4f}" for edge in edges]

    bins = []
    for index in range(bin_count):
        upper_inclusive = index == bin_count - 1
        right_bracket = "]" if upper_inclusive else ")"
        label = f"{prefix}{index + 1}: [{formatted[index]}, {formatted[index + 1]}{right_bracket} {unit}".strip()
        bins.append(
            {
                "bin_index": index,
                "lower": edges[index],
                "upper": edges[index + 1],
                "upper_inclusive": upper_inclusive,
                "label": label,
            }
        )
    return bins


def assign_bin(value, bins):
    """Assign a single numeric measurement to its unique covering bin."""
    numeric = _require_finite_float(value, "size_value")
    for bin_spec in bins:
        if bin_spec["upper_inclusive"]:
            if bin_spec["lower"] <= numeric <= bin_spec["upper"]:
                return bin_spec["bin_index"]
        elif bin_spec["lower"] <= numeric < bin_spec["upper"]:
            return bin_spec["bin_index"]
    raise ValueError(
        f"Value {numeric} does not fall inside any bin interval "
        f"[{bins[0]['lower']}, {bins[-1]['upper']}]"
    )


def _safe_mean(values):
    return statistics.fmean(values) if values else None


def _safe_median(values):
    return statistics.median(values) if values else None


def verify_cone_counts(bin_rows, expected_total):
    """Assert that every ground-truth cone is counted once and categories sum cleanly."""
    total_across_bins = 0
    for row in bin_rows:
        gt_count = row["gt_count"]
        matched = row["matched_count"]
        partial = row["partial_localization_count"]
        misses = row["miss_count"]
        detected = row["detected_count"]
        if matched + partial + misses != gt_count:
            raise ValueError(
                f"Category count mismatch in bin '{row['bin_label']}': "
                f"matched({matched}) + partial({partial}) + miss({misses}) != gt_count({gt_count})"
            )
        if matched + partial != detected:
            raise ValueError(
                f"Detected count mismatch in bin '{row['bin_label']}': "
                f"matched({matched}) + partial({partial}) != detected({detected})"
            )
        total_across_bins += gt_count
    if total_across_bins != expected_total:
        raise ValueError(
            f"Bin count total mismatch: sum(bin gt_count)={total_across_bins} != expected={expected_total}"
        )


def _validate_cone_rows(cone_rows):
    """Normalize and validate ground-truth cone object rows before binning."""
    valid_statuses = {"matched", "partial_localization", "miss"}
    normalized = []
    for index, row in enumerate(cone_rows):
        status = str(row.get("status", "")).strip()
        if status not in valid_statuses:
            raise ValueError(
                f"Invalid status {status!r} for cone row {index}; expected one of {sorted(valid_statuses)}"
            )
        height_px = _require_finite_float(row.get("height_px"), f"row[{index}].height_px")
        area_px = _require_finite_float(row.get("area_px"), f"row[{index}].area_px")
        if height_px <= 0 or area_px <= 0:
            raise ValueError(
                f"Cone row {index} must have positive height_px and area_px; got height={height_px}, area={area_px}"
            )
        raw_iou = row.get("best_matching_iou")
        if status in ("matched", "partial_localization"):
            match_iou = _require_finite_float(raw_iou, f"row[{index}].best_matching_iou")
            if not 0.0 <= match_iou <= 1.0:
                raise ValueError(
                    f"Cone row {index} has out-of-range matched IoU {match_iou}; expected [0, 1]"
                )
        else:
            # Miss rows may have NaN/empty best_matching_iou when no same-class prediction exists.
            if raw_iou is None or str(raw_iou).strip() == "":
                match_iou = None
            else:
                parsed = float(raw_iou)
                match_iou = parsed if math.isfinite(parsed) else None
        normalized.append(
            {
                "status": status,
                "height_px": height_px,
                "area_px": area_px,
                "best_matching_iou": match_iou,
            }
        )
    return normalized


def summarize_cone_scale_bins(
    cone_rows,
    measurement,
    num_bins=DEFAULT_NUM_BINS,
    confidence=CONF_THRESHOLD,
    iou_threshold=IOU_THRESHOLD,
    good_iou_threshold=GOOD_IOU_THRESHOLD,
):
    """Group ground-truth cones into distribution-derived bins and compute diagnostics."""
    if measurement not in ("height_px", "area_px"):
        raise ValueError(f"Unsupported measurement '{measurement}'; expected 'height_px' or 'area_px'")
    normalized = _validate_cone_rows(cone_rows)
    if not normalized:
        raise ValueError("No ground-truth cone objects available for cone scale analysis")

    unit = "px" if measurement == "height_px" else "px²"
    values = [row[measurement] for row in normalized]
    bins = build_distribution_bins(values, num_bins=num_bins, unit=unit)

    # Place every cone row into exactly one bin bucket using its index to guard against duplicates.
    buckets = {bin_spec["bin_index"]: [] for bin_spec in bins}
    assigned_indices = set()
    for row_index, row in enumerate(normalized):
        bin_index = assign_bin(row[measurement], bins)
        buckets[bin_index].append(row)
        assigned_indices.add(row_index)
    if len(assigned_indices) != len(normalized):
        raise ValueError("Not every ground-truth cone was assigned to a bin")

    total_cones = len(normalized)
    bin_rows = []
    for bin_spec in bins:
        items = buckets[bin_spec["bin_index"]]
        gt_count = len(items)
        matched_items = [r for r in items if r["status"] == "matched"]
        partial_items = [r for r in items if r["status"] == "partial_localization"]
        miss_items = [r for r in items if r["status"] == "miss"]
        detected_items = matched_items + partial_items

        matched_count = len(matched_items)
        partial_count = len(partial_items)
        miss_count = len(miss_items)
        detected_count = len(detected_items)

        matched_ious = [r["best_matching_iou"] for r in matched_items]
        partial_ious = [r["best_matching_iou"] for r in partial_items]
        detected_ious = [r["best_matching_iou"] for r in detected_items]
        meas_values = [r[measurement] for r in items]
        heights = [r["height_px"] for r in items]
        areas = [r["area_px"] for r in items]

        # Compute recall using the existing definition: matched + partial_localization over GT.
        bin_rows.append(
            {
                "measurement": measurement,
                "bin_index": bin_spec["bin_index"],
                "bin_label": bin_spec["label"],
                "bin_lower": bin_spec["lower"],
                "bin_upper": bin_spec["upper"],
                "upper_inclusive": bin_spec["upper_inclusive"],
                "observed_min": min(meas_values) if meas_values else None,
                "observed_max": max(meas_values) if meas_values else None,
                "gt_count": gt_count,
                "share_of_gt_cones": gt_count / total_cones,
                "matched_count": matched_count,
                "partial_localization_count": partial_count,
                "miss_count": miss_count,
                "detected_count": detected_count,
                "recall": detected_count / gt_count if gt_count else None,
                "strict_recall_iou50": matched_count / gt_count if gt_count else None,
                "miss_rate": miss_count / gt_count if gt_count else None,
                "detection_failure_rate": miss_count / gt_count if gt_count else None,
                "localization_failure_rate": partial_count / gt_count if gt_count else None,
                "localization_failure_among_detected": (
                    partial_count / detected_count if detected_count else None
                ),
                "matched_mean_iou": _safe_mean(matched_ious),
                "matched_median_iou": _safe_median(matched_ious),
                "detected_mean_iou": _safe_mean(detected_ious),
                "detected_median_iou": _safe_median(detected_ious),
                "partial_mean_iou": _safe_mean(partial_ious),
                "partial_median_iou": _safe_median(partial_ious),
                "mean_height_px": _safe_mean(heights),
                "median_height_px": _safe_median(heights),
                "mean_area_px": _safe_mean(areas),
                "median_area_px": _safe_median(areas),
                "conf_threshold": confidence,
                "iou_match_threshold": iou_threshold,
                "good_iou_threshold": good_iou_threshold,
            }
        )

    verify_cone_counts(bin_rows, expected_total=total_cones)
    return bin_rows


def describe_failure_pattern(bin_rows, label):
    """Return a concise, factual, non-causal description of observed bin miss rates."""
    if not bin_rows:
        return f"{label}: no bins available."
    if len(bin_rows) == 1:
        only = bin_rows[0]
        return (
            f"{label}: all {only['gt_count']} cones fell into a single bin ({only['bin_label']}), "
            f"with miss rate {only['miss_rate']:.1%} and partial-localization rate "
            f"{only['localization_failure_rate']:.1%}."
        )

    lowest = min(bin_rows, key=lambda r: r["miss_rate"])
    highest = max(bin_rows, key=lambda r: r["miss_rate"])
    spread = highest["miss_rate"] - lowest["miss_rate"]
    smallest_bin = bin_rows[0]
    largest_bin = bin_rows[-1]
    small_sample_bins = [r["bin_label"] for r in bin_rows if r["gt_count"] < 30]
    caveat = (
        f" Note: low sample count (<30 cones) in {', '.join(small_sample_bins)}."
        if small_sample_bins
        else ""
    )
    return (
        f"{label}: observed miss rate ranges from {lowest['miss_rate']:.1%} ({lowest['bin_label']}, "
        f"n={lowest['gt_count']}) to {highest['miss_rate']:.1%} ({highest['bin_label']}, "
        f"n={highest['gt_count']}) — spread of {spread * 100:.1f} percentage points. "
        f"Smallest bin miss rate: {smallest_bin['miss_rate']:.1%}; "
        f"largest bin miss rate: {largest_bin['miss_rate']:.1%}.{caveat}"
    )


def _fmt_num(value, decimals=4):
    """Format an optional float for Markdown tables."""
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _fmt_pct(value):
    """Format an optional proportion as a percentage string."""
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _render_bin_markdown_table(bin_rows):
    """Render one cone scale bin table in GitHub-flavored Markdown."""
    lines = [
        "| Bin | GT | Matched | Partial (Loc.) | Missed (Det.) | Recall | Det. Fail | Loc. Fail (of GT) | Matched IoU (mean / median) | All Detected IoU (mean / median) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in bin_rows:
        matched_iou = f"{_fmt_num(row['matched_mean_iou'], 3)} / {_fmt_num(row['matched_median_iou'], 3)}"
        detected_iou = f"{_fmt_num(row['detected_mean_iou'], 3)} / {_fmt_num(row['detected_median_iou'], 3)}"
        lines.append(
            f"| {row['bin_label']} | {row['gt_count']} | {row['matched_count']} | "
            f"{row['partial_localization_count']} | {row['miss_count']} | "
            f"{_fmt_pct(row['recall'])} | {_fmt_pct(row['detection_failure_rate'])} | "
            f"{_fmt_pct(row['localization_failure_rate'])} | {matched_iou} | {detected_iou} |"
        )
    return "\n".join(lines)


def render_cone_scale_summary(
    cone_rows,
    dist_rows,
    height_bins,
    area_bins,
    confidence=CONF_THRESHOLD,
    iou_threshold=IOU_THRESHOLD,
    good_iou_threshold=GOOD_IOU_THRESHOLD,
    image_size=IMAGE_SIZE,
    num_bins=DEFAULT_NUM_BINS,
):
    """Render a concise, factual, non-causal Markdown summary for cone scale diagnostics."""
    normalized = _validate_cone_rows(cone_rows)
    total = len(normalized)
    matched = [r for r in normalized if r["status"] == "matched"]
    partial = [r for r in normalized if r["status"] == "partial_localization"]
    misses = [r for r in normalized if r["status"] == "miss"]
    detected = matched + partial

    matched_ious = [r["best_matching_iou"] for r in matched]
    detected_ious = [r["best_matching_iou"] for r in detected]
    partial_ious = [r["best_matching_iou"] for r in partial]

    lines = [
        "# Experiment 01 — Cone Scale & Failure Analysis Summary",
        "",
        "## Evaluation Settings & Definitions",
        "",
        f"- **Class analyzed:** `{CONE_CLASS_NAME}` (class ID `{CONE_CLASS_ID}`)",
        f"- **Image size (`imgsz`):** `{image_size}`",
        f"- **Confidence threshold:** `{confidence:.3f}`",
        f"- **Matching rule:** greedy, class-specific, one-to-one (sorted by IoU descending)",
        f"- **Matching IoU threshold:** `{iou_threshold:.3f}`",
        f"- **Good localization threshold (`matched`):** `IoU >= {good_iou_threshold:.2f}`",
        f"- **Partial localization (`partial_localization` — localization failure):** `{iou_threshold:.2f} <= IoU < {good_iou_threshold:.2f}`",
        f"- **Miss (`miss` — detection failure):** no accepted same-class match at `IoU >= {iou_threshold:.2f}`",
        "- **Recall definition (preserved):** `(matched + partial_localization) / gt_count`",
        f"- **Binning method:** distribution-derived quantile bins (requested `num_bins={num_bins}`; collapsed automatically if cut points tie)",
        "- **Count invariant:** every ground-truth cone is assigned to exactly one bin and one status (`matched + partial_localization + miss == gt_count`)",
        "",
        "## Overall Cone Breakdown",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Ground-truth cones | {total} |",
        f"| Matched (`IoU >= {good_iou_threshold:.2f}`) | {len(matched)} ({_fmt_pct(len(matched) / total)}) |",
        f"| Partial localization (`{iou_threshold:.2f} <= IoU < {good_iou_threshold:.2f}`) | {len(partial)} ({_fmt_pct(len(partial) / total)}) |",
        f"| Completely missed (detection failure) | {len(misses)} ({_fmt_pct(len(misses) / total)}) |",
        f"| Recall (matched + partial) | {_fmt_pct(len(detected) / total)} |",
        f"| Strict recall (`IoU >= {good_iou_threshold:.2f}`) | {_fmt_pct(len(matched) / total)} |",
        f"| Localization failure share of detected cones | {_fmt_pct(len(partial) / len(detected) if detected else None)} |",
        f"| Matched IoU (mean / median) | {_fmt_num(_safe_mean(matched_ious), 3)} / {_fmt_num(_safe_median(matched_ious), 3)} |",
        f"| All detected IoU (mean / median) | {_fmt_num(_safe_mean(detected_ious), 3)} / {_fmt_num(_safe_median(detected_ious), 3)} |",
        f"| Partial-localization IoU (mean / median) | {_fmt_num(_safe_mean(partial_ious), 3)} / {_fmt_num(_safe_median(partial_ious), 3)} |",
        "",
        "## Validation Cone Scale Distribution",
        "",
        "| Measurement | Count | Min | P10 | Q1 | Median | Q3 | P90 | Max | Mean | Std |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dist_rows:
        lines.append(
            f"| `{row['measurement']}` | {row['count']} | {row['min']:.1f} | {row['p10']:.1f} | "
            f"{row['q1']:.1f} | {row['median']:.1f} | {row['q3']:.1f} | {row['p90']:.1f} | "
            f"{row['max']:.1f} | {row['mean']:.1f} | {row['std']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Cone Performance by Height Bin (Distribution-Derived)",
            "",
            _render_bin_markdown_table(height_bins),
            "",
            f"Height bin count check: `sum(gt_count) = {sum(r['gt_count'] for r in height_bins)}` (matches `{total}`).",
            "",
            "## Cone Performance by Area Bin (Distribution-Derived)",
            "",
            _render_bin_markdown_table(area_bins),
            "",
            f"Area bin count check: `sum(gt_count) = {sum(r['gt_count'] for r in area_bins)}` (matches `{total}`).",
            "",
            "## Observed Pattern (Descriptive, Non-Causal)",
            "",
            f"- {describe_failure_pattern(height_bins, 'Height bins')}",
            f"- {describe_failure_pattern(area_bins, 'Area bins')}",
            "",
            "## Limitations & Interpretation Caveats",
            "",
            "- **Correlation is not causation:** Higher miss or partial-localization rates in smaller (or larger) bins do not prove bounding-box scale itself causes failure.",
            "- **Confounding visual factors:** Bounding-box size can correlate with camera distance, blur, low effective pixel detail, occlusion, truncation, lighting/contrast, background clutter, label ambiguity, and crowded scenes (greedy matching contention).",
            f"- **Threshold sensitivity:** Counts depend on `conf={confidence:.2f}`, `iou_match={iou_threshold:.2f}`, and `good_iou={good_iou_threshold:.2f}`.",
            "- **Class-specific matching:** Cross-class confusions (e.g. a cone predicted as `person` or `stop_sign`) are counted as `miss` under the existing matching rule.",
            "- **Split-specific bins:** Quantile edges are derived from this validation split and describe its observed cone distribution only.",
            "",
            "## Saved Files",
            "",
            "- `cone_scale_distribution.csv` — summary statistics for cone height and area.",
            "- `cone_scale_bins_height.csv` — per-bin metrics using distribution-derived height bins.",
            "- `cone_scale_bins_area.csv` — per-bin metrics using distribution-derived area bins.",
            "- `cone_size_analysis_summary.md` — this summary report.",
            "- `cone_failure_breakdown_by_scale.png` — stacked failure-category chart (when generated via full analysis).",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv_rows(output_path, columns, rows):
    """Write a list of dicts to CSV using the Python standard library."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            formatted = {}
            for col in columns:
                val = row.get(col)
                if val is None:
                    formatted[col] = ""
                elif isinstance(val, float):
                    formatted[col] = f"{val:.6f}"
                else:
                    formatted[col] = val
            writer.writerow(formatted)


def load_object_results_csv(csv_path):
    """Load cone/object rows from a previously generated object_results.csv."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"object_results.csv not found: {csv_path}")
    required_columns = {"class_id", "status", "height_px", "area_px", "best_matching_iou"}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required_columns.issubset(set(reader.fieldnames)):
            missing = sorted(required_columns - set(reader.fieldnames or []))
            raise ValueError(f"Missing required column(s) in {csv_path}: {missing}")
        rows = []
        for row in reader:
            row["class_id"] = int(row["class_id"])
            rows.append(row)
    return rows


def analyze_cone_objects(
    object_rows,
    output_dir,
    num_bins=DEFAULT_NUM_BINS,
    confidence=CONF_THRESHOLD,
    iou_threshold=IOU_THRESHOLD,
    good_iou_threshold=GOOD_IOU_THRESHOLD,
    image_size=IMAGE_SIZE,
):
    """Compute and save cone-focused distribution bins, CSV outputs, and Markdown summary."""
    cone_rows = [row for row in object_rows if int(row["class_id"]) == CONE_CLASS_ID]
    if not cone_rows:
        raise ValueError(f"No ground-truth '{CONE_CLASS_NAME}' objects (class_id={CONE_CLASS_ID}) found")

    dist_rows = [
        compute_distribution_stats([r["height_px"] for r in cone_rows], "height_px"),
        compute_distribution_stats([r["area_px"] for r in cone_rows], "area_px"),
    ]
    height_bins = summarize_cone_scale_bins(
        cone_rows,
        measurement="height_px",
        num_bins=num_bins,
        confidence=confidence,
        iou_threshold=iou_threshold,
        good_iou_threshold=good_iou_threshold,
    )
    area_bins = summarize_cone_scale_bins(
        cone_rows,
        measurement="area_px",
        num_bins=num_bins,
        confidence=confidence,
        iou_threshold=iou_threshold,
        good_iou_threshold=good_iou_threshold,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(output_dir / "cone_scale_distribution.csv", CONE_DISTRIBUTION_COLUMNS, dist_rows)
    write_csv_rows(output_dir / "cone_scale_bins_height.csv", CONE_BIN_COLUMNS, height_bins)
    write_csv_rows(output_dir / "cone_scale_bins_area.csv", CONE_BIN_COLUMNS, area_bins)

    summary_text = render_cone_scale_summary(
        cone_rows=cone_rows,
        dist_rows=dist_rows,
        height_bins=height_bins,
        area_bins=area_bins,
        confidence=confidence,
        iou_threshold=iou_threshold,
        good_iou_threshold=good_iou_threshold,
        image_size=image_size,
        num_bins=num_bins,
    )
    summary_path = output_dir / "cone_size_analysis_summary.md"
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "cone_count": len(cone_rows),
        "distribution": dist_rows,
        "height_bins": height_bins,
        "area_bins": area_bins,
        "summary_path": summary_path,
    }


def dimensions(box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return width, height, width * height, width / height


def summarize(objects, group_column=None):
    """Aggregate GT metrics by class, optionally by one size group."""
    import pandas as pd

    groups = ["class_id", "class_name"]
    if group_column:
        groups.append(group_column)
    rows = []
    for keys, frame in objects.groupby(groups, observed=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(groups, keys))
        counts = frame["status"].value_counts()
        total = len(frame)
        matched, partial, misses = (int(counts.get(s, 0)) for s in ("matched", "partial_localization", "miss"))
        row.update({
            "gt_count": total, "matched_count": matched,
            "partial_localization_count": partial, "miss_count": misses,
            "recall": (matched + partial) / total if total else float("nan"),
            "miss_rate": misses / total if total else float("nan"),
        })
        for field in ("height_px", "area_px", "aspect_ratio"):
            row[f"mean_{field}"] = frame[field].mean()
            row[f"median_{field}"] = frame[field].median()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_miss_rate(summary, group_column, output_path, title, xlabel):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    for class_id, class_name in CLASS_NAMES.items():
        subset = summary[summary["class_id"] == class_id]
        if not subset.empty:
            ax.plot(subset[group_column].astype(str), subset["miss_rate"], marker="o", label=class_name)
    ax.set(title=title, xlabel=xlabel, ylabel="Miss rate")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    if ax.lines:
        ax.legend(title="Class")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def create_cone_scale_plot(height_bins, area_bins, output_path):
    """Plot stacked matched / partial-localization / miss shares for cone scale bins."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    panels = [
        (axes[0], height_bins, "Cone outcomes by height bin", "Distribution-derived height bin"),
        (axes[1], area_bins, "Cone outcomes by area bin", "Distribution-derived area bin"),
    ]
    for ax, rows, title, xlabel in panels:
        labels = [row["bin_label"] for row in rows]
        matched_rates = [row["matched_count"] / row["gt_count"] for row in rows]
        partial_rates = [row["partial_localization_count"] / row["gt_count"] for row in rows]
        miss_rates = [row["miss_count"] / row["gt_count"] for row in rows]
        x = list(range(len(labels)))

        ax.bar(x, matched_rates, label=f"Matched (IoU ≥ {GOOD_IOU_THRESHOLD:.2f})", color="#2e8b57")
        ax.bar(
            x,
            partial_rates,
            bottom=matched_rates,
            label="Partial localization (loc. failure)",
            color="#e69f00",
        )
        bottom_miss = [m + p for m, p in zip(matched_rates, partial_rates)]
        ax.bar(x, miss_rates, bottom=bottom_miss, label="Missed (det. failure)", color="#d55e00")

        for idx, row in enumerate(rows):
            ax.text(idx, 1.02, f"n={row['gt_count']}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
        ax.set(title=title, xlabel=xlabel, ylabel="Share of GT cones" if ax is axes[0] else "")
        ax.set_ylim(0, 1.12)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Experiment 01: Cone detection vs localization outcomes across validation scale bins")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def create_plots(objects, height_summary, area_summary, aspect_summary, output_dir, cone_height_bins=None, cone_area_bins=None):
    import matplotlib.pyplot as plt

    plot_miss_rate(height_summary, "height_bin", output_dir / "miss_rate_by_height.png", "Miss rate by GT height", "GT box height")
    plot_miss_rate(area_summary, "area_bin", output_dir / "miss_rate_by_area.png", "Miss rate by GT area", "GT box area (pixels²)")
    plot_miss_rate(aspect_summary, "aspect_bin", output_dir / "miss_rate_by_aspect_ratio.png", "Miss rate by GT aspect ratio", "GT width / height")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for class_id, class_name in CLASS_NAMES.items():
        vals = objects.loc[objects.class_id == class_id, "height_px"]
        if not vals.empty:
            axes[class_id].hist(vals, bins=30, alpha=0.75)
        axes[class_id].set(title=class_name, xlabel="GT height (px)", ylabel="Object count")
    fig.suptitle("Ground-truth object-height distributions")
    fig.tight_layout()
    fig.savefig(output_dir / "class_size_distributions.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for status in ("matched", "partial_localization", "miss"):
        values = objects.loc[objects.status == status, "height_px"]
        if len(values):
            ax.hist(values, bins=30, alpha=0.5, label=f"{status} (n={len(values)})")
    ax.set(title="Detected and missed GT object heights", xlabel="GT height (px)", ylabel="Object count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "detected_vs_missed_heights.png", dpi=160)
    plt.close(fig)

    if cone_height_bins and cone_area_bins:
        create_cone_scale_plot(
            cone_height_bins,
            cone_area_bins,
            output_dir / "cone_failure_breakdown_by_scale.png",
        )


def run_analysis(model_path, dataset_path, output_dir, confidence, iou_threshold, image_size, num_bins=DEFAULT_NUM_BINS):
    import pandas as pd
    from PIL import Image
    from ultralytics import YOLO

    val_images, val_labels = dataset_path / "val/images", dataset_path / "val/labels"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not val_images.is_dir():
        raise FileNotFoundError(f"Validation images not found: {val_images}")
    if not val_labels.is_dir():
        raise FileNotFoundError(f"Validation labels directory not found: {val_labels}")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    images = sorted(p for p in val_images.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"No supported validation images found in {val_images}")

    image_audit, object_rows, false_positive_rows = [], [], []
    for image_path in images:
        label_path = val_labels / f"{image_path.stem}.txt"
        if not label_path.is_file():
            image_audit.append({"image": image_path.name, "label_status": "missing", "gt_count": 0})
            gt = []
        else:
            with Image.open(image_path) as image:
                image_wh = image.size
            gt = load_ground_truth(label_path, *image_wh, image_path.name)
            image_audit.append({"image": image_path.name, "label_status": "empty" if not gt else "present", "gt_count": len(gt)})
        result = model.predict(source=image_path, imgsz=image_size, conf=confidence, verbose=False)[0]
        predictions = []
        if result.boxes is not None:
            for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                class_id = int(cls)
                if class_id in CLASS_NAMES:
                    predictions.append({"class_id": class_id, "box": box.tolist(), "confidence": float(conf)})
        matches, unmatched_gt, unmatched_pred = match_objects(gt, predictions, iou_threshold)
        best_ious = best_same_class_ious(gt, predictions)
        image_audit[-1]["prediction_count"] = len(predictions)
        image_audit[-1]["unmatched_prediction_count"] = len(unmatched_pred)
        for gi, obj in enumerate(gt):
            width, height, area, aspect = dimensions(obj["box"])
            if gi not in matches:
                status = "miss"
                best_iou, pred_conf = best_ious[gi]
            else:
                pi, best_iou = matches[gi]
                pred_conf = predictions[pi]["confidence"]
                status = "matched" if best_iou >= GOOD_IOU_THRESHOLD else "partial_localization"
            object_rows.append({
                "image": image_path.name, "class_id": obj["class_id"],
                "class_name": CLASS_NAMES[obj["class_id"]], "status": status,
                "best_matching_iou": best_iou, "matching_prediction_confidence": pred_conf,
                "width_px": width, "height_px": height, "area_px": area,
                "aspect_ratio": aspect,
            })
        for pi in sorted(unmatched_pred):
            pred = predictions[pi]
            w, h, area, aspect = dimensions(pred["box"])
            false_positive_rows.append({"image": image_path.name, "class_id": pred["class_id"], "class_name": CLASS_NAMES[pred["class_id"]], "confidence": pred["confidence"], "width_px": w, "height_px": h, "area_px": area, "aspect_ratio": aspect})

    objects = pd.DataFrame(object_rows, columns=["image", "class_id", "class_name", "status", "best_matching_iou", "matching_prediction_confidence", "width_px", "height_px", "area_px", "aspect_ratio"])
    if objects.empty:
        raise ValueError("Validation images contain no ground-truth objects for the configured classes")
    objects["height_bin"] = pd.cut(objects.height_px, HEIGHT_EDGES, labels=HEIGHT_LABELS, right=False)
    objects["area_bin"] = pd.cut(objects.area_px, AREA_EDGES, labels=AREA_LABELS, right=False)
    objects["aspect_bin"] = pd.cut(objects.aspect_ratio, ASPECT_EDGES, labels=ASPECT_LABELS, right=False)

    class_summary = summarize(objects)
    height_summary = summarize(objects, "height_bin")
    area_summary = summarize(objects, "area_bin")
    aspect_summary = summarize(objects, "aspect_bin")
    objects.to_csv(output_dir / "object_results.csv", index=False)
    class_summary.to_csv(output_dir / "class_summary.csv", index=False)
    height_summary.to_csv(output_dir / "height_summary.csv", index=False)
    area_summary.to_csv(output_dir / "area_summary.csv", index=False)
    aspect_summary.to_csv(output_dir / "aspect_ratio_summary.csv", index=False)
    pd.DataFrame(image_audit).to_csv(output_dir / "image_audit.csv", index=False)
    pd.DataFrame(false_positive_rows, columns=["image", "class_id", "class_name", "confidence", "width_px", "height_px", "area_px", "aspect_ratio"]).to_csv(output_dir / "false_positives.csv", index=False)

    # Generate distribution-derived cone scale diagnostics and summary markdown.
    cone_results = analyze_cone_objects(
        object_rows,
        output_dir=output_dir,
        num_bins=num_bins,
        confidence=confidence,
        iou_threshold=iou_threshold,
        good_iou_threshold=GOOD_IOU_THRESHOLD,
        image_size=image_size,
    )
    create_plots(
        objects,
        height_summary,
        area_summary,
        aspect_summary,
        output_dir,
        cone_height_bins=cone_results["height_bins"],
        cone_area_bins=cone_results["area_bins"],
    )

    print("Matching: class-specific greedy one-to-one; candidate pairs sorted by IoU descending.")
    print(f"Confidence threshold: {confidence:.3f}; IoU match threshold: {iou_threshold:.3f}; good localization: {GOOD_IOU_THRESHOLD:.2f}.")
    print("Recall counts matched + partial_localization; miss_rate counts GT objects with no match at the IoU threshold.")
    present_labels = sum(r["label_status"] == "present" for r in image_audit)
    empty_labels = sum(r["label_status"] == "empty" for r in image_audit)
    missing_labels = sum(r["label_status"] == "missing" for r in image_audit)
    print(f"Validation images: {len(image_audit)}")
    print(f"Label files: present={present_labels}, empty={empty_labels}, missing={missing_labels}")
    print(f"Ground-truth annotations loaded: {len(object_rows)}")
    print(f"Cone GT objects analyzed in distribution-derived bins: {cone_results['cone_count']}")
    print("Previously reported counts: 4,776 preprocessed annotations vs 4,763 Ultralytics validation instances (difference: 13). Compare this audit count and label files against the validator's exact dataset YAML, split, class filtering, and invalid-label handling; no labels are changed by this script.")
    print(f"Unmatched predictions (false positives): {len(false_positive_rows)}; saved separately.")
    print(f"Results saved to {output_dir.resolve()}")
    print("\nClass summary:\n", class_summary.round(3).to_string(index=False))
    print(f"\nCone scale summary saved to {cone_results['summary_path']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/detect/runs/detect/yolo26n_navigation_baseline/weights/best.pt"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/navigation"))
    parser.add_argument("--output", type=Path, default=Path("results/experiment_01"))
    parser.add_argument("--confidence", type=float, default=CONF_THRESHOLD)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--num-bins",
        type=int,
        default=DEFAULT_NUM_BINS,
        help="Number of distribution-derived quantile bins for cone scale analysis (default: 4).",
    )
    parser.add_argument(
        "--object-results",
        type=Path,
        default=None,
        help=(
            "Optional existing object_results.csv to compute cone distribution bins and summary "
            "without re-running model inference."
        ),
    )
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or not 0 <= args.iou <= 1 or args.imgsz <= 0:
        parser.error("confidence and IoU must be in [0, 1], and imgsz must be positive")
    if args.num_bins < 2:
        parser.error("--num-bins must be >= 2")
    return args


def main():
    args = parse_args()
    if args.object_results is not None:
        object_rows = load_object_results_csv(args.object_results)
        cone_results = analyze_cone_objects(
            object_rows,
            output_dir=args.output,
            num_bins=args.num_bins,
            confidence=args.confidence,
            iou_threshold=args.iou,
            good_iou_threshold=GOOD_IOU_THRESHOLD,
            image_size=args.imgsz,
        )
        print(f"Cone GT objects analyzed: {cone_results['cone_count']}")
        print(f"Cone scale CSVs and summary saved to {args.output.resolve()}")
        return
    run_analysis(args.model, args.dataset, args.output, args.confidence, args.iou, args.imgsz, num_bins=args.num_bins)


if __name__ == "__main__":
    main()

