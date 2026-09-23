from pathlib import Path

import pandas as pd


REPORT = Path("results/cone_analysis/cone_failure_report.csv")


def main():
    if not REPORT.exists():
        raise FileNotFoundError(f"Report not found: {REPORT}")

    df = pd.read_csv(REPORT)

    # Calculate box area in pixels.
    df["area_px"] = df["width_px"] * df["height_px"]

    # Calculate average object dimensions by outcome.
    summary = (
        df.groupby("category")
        .agg(
            count=("category", "size"),
            avg_width_px=("width_px", "mean"),
            avg_height_px=("height_px", "mean"),
            avg_area_px=("area_px", "mean"),
            median_area_px=("area_px", "median"),
        )
        .sort_index()
    )

    print("\n" + "=" * 80)
    print("CONE FAILURE ANALYSIS — OBJECT SIZE")
    print("=" * 80)

    print(summary.round(2).to_string())

    # --------------------------------------------------
    # Size bins
    # --------------------------------------------------

    bins = [0, 20, 40, 80, 160, float("inf")]
    labels = [
        "<20 px",
        "20–40 px",
        "40–80 px",
        "80–160 px",
        ">160 px",
    ]

    df["height_bin"] = pd.cut(
        df["height_px"],
        bins=bins,
        labels=labels,
        right=False,
    )

    size_table = pd.crosstab(
        df["height_bin"],
        df["category"],
    )

    print("\n" + "=" * 80)
    print("FAILURES BY OBJECT HEIGHT")
    print("=" * 80)

    print(size_table.to_string())

    # --------------------------------------------------
    # Miss rate by size
    # --------------------------------------------------

    size_total = (
        df.groupby("height_bin", observed=False)
        .size()
        .rename("total")
    )

    size_misses = (
        df[df["category"] == "miss"]
        .groupby("height_bin", observed=False)
        .size()
        .rename("misses")
    )

    miss_rate = pd.concat(
        [size_total, size_misses],
        axis=1,
    ).fillna(0)

    miss_rate["miss_rate"] = (
        miss_rate["misses"] / miss_rate["total"]
    )

    print("\n" + "=" * 80)
    print("MISS RATE BY OBJECT HEIGHT")
    print("=" * 80)

    print(
        miss_rate.round(3).to_string()
    )


if __name__ == "__main__":
    main()