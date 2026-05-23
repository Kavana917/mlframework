"""EDA plots: how profile fields relate to ROM, SPEED, and STABILITY."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ("ROM", "SPEED", "STABILITY")
ACTIVITY_ORDER = ("sedentary", "moderate", "active")
ACTIVITY_COLORS = {"sedentary": "#c44e52", "moderate": "#4c72b0", "active": "#55a868"}

PROFILE_NUMERIC = (
    "age",
    "height_cm",
    "weight_kg",
    "bmi",
    "strength_decay",
    "sarcopenia_years",
    "noise_amplitude_rad",
    "dynamic_velocity_factor",
    "jerk_filter_passes",
    "rom_target_deg",
)

BMI_THRESHOLD = 30.0


def _ensure_activity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["activity_level"] = pd.Categorical(
        df["activity_level"], categories=ACTIVITY_ORDER, ordered=True
    )
    return df


def _scatter_trend(ax, x, y, color=None, alpha=0.35, s=12):
    ax.scatter(x, y, c=color, alpha=alpha, s=s, edgecolors="none")
    if len(x) >= 3:
        order = np.argsort(x)
        xs = np.asarray(x)[order]
        ys = np.asarray(y)[order]
        coef = np.polyfit(xs, ys, 1)
        xl = np.linspace(xs.min(), xs.max(), 50)
        ax.plot(xl, np.polyval(coef, xl), color="black", linewidth=1.2, alpha=0.7)


def plot_distributions(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, col in zip(axes, METRICS):
        ax.hist(df[col], bins=40, color="#4c72b0", edgecolor="white", alpha=0.85)
        ax.set_xlabel(col)
        ax.set_ylabel("count")
    fig.suptitle(f"{movement_label}: metric distributions", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "01_distributions.png", dpi=150)
    plt.close(fig)


def plot_age_vs_metrics(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, METRICS):
        for act in ACTIVITY_ORDER:
            sub = df[df["activity_level"] == act]
            _scatter_trend(
                ax,
                sub["age"],
                sub[metric],
                color=ACTIVITY_COLORS[act],
            )
        ax.axvline(40, color="gray", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_xlabel("age (years)")
        ax.set_ylabel(metric)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=ACTIVITY_COLORS[a],
            markersize=8,
            label=a,
        )
        for a in ACTIVITY_ORDER
    ]
    axes[0].legend(handles=handles, title="activity", fontsize=8)
    fig.suptitle(
        f"{movement_label}: age vs metrics (dashed = sarcopenia plateau at 40y)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "02_age_vs_metrics.png", dpi=150)
    plt.close(fig)


def plot_activity_boxplots(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, METRICS):
        data = [df.loc[df["activity_level"] == a, metric].values for a in ACTIVITY_ORDER]
        bp = ax.boxplot(data, tick_labels=list(ACTIVITY_ORDER), patch_artist=True)
        for patch, act in zip(bp["boxes"], ACTIVITY_ORDER):
            patch.set_facecolor(ACTIVITY_COLORS[act])
            patch.set_alpha(0.6)
        ax.set_ylabel(metric)
    fig.suptitle(f"{movement_label}: metrics by activity level", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "03_activity_boxplots.png", dpi=150)
    plt.close(fig)


def plot_bmi_vs_metrics(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    bmi_max = df["bmi"].max()
    for ax, metric in zip(axes, METRICS):
        ax.axvspan(BMI_THRESHOLD, max(bmi_max, BMI_THRESHOLD + 1), alpha=0.08, color="orange")
        ax.axvline(BMI_THRESHOLD, color="orange", linestyle="--", linewidth=1.2, label="BMI 30")
        for act in ACTIVITY_ORDER:
            sub = df[df["activity_level"] == act]
            _scatter_trend(
                ax,
                sub["bmi"],
                sub[metric],
                color=ACTIVITY_COLORS[act],
            )
        ax.set_xlabel("BMI")
        ax.set_ylabel(metric)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        f"{movement_label}: BMI vs metrics (shaded: BMI >= 30 clinical ROM zone)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "04_bmi_vs_metrics.png", dpi=150)
    plt.close(fig)


def plot_profile_drivers(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    drivers = (
        "strength_decay",
        "dynamic_velocity_factor",
        "noise_amplitude_rad",
        "rom_target_deg",
    )
    fig, axes = plt.subplots(len(drivers), 3, figsize=(12, 10))
    for i, driver in enumerate(drivers):
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            _scatter_trend(ax, df[driver], df[metric], color="#4c72b0")
            if i == len(drivers) - 1:
                ax.set_xlabel(driver)
            if j == 0:
                ax.set_ylabel(metric)
            else:
                ax.set_ylabel("")
    fig.suptitle(f"{movement_label}: derived profile drivers vs metrics", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "05_profile_drivers.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out: Path, movement_label: str) -> pd.DataFrame:
    cols = list(PROFILE_NUMERIC)
    if "sex" in df.columns:
        df = df.copy()
        df["sex_m"] = (df["sex"].astype(str).str.upper() == "M").astype(float)
        cols = cols + ["sex_m"]
    all_cols = cols + list(METRICS)
    corr = df[all_cols].corr(numeric_only=True)
    sub = corr.loc[cols, list(METRICS)]

    fig, ax = plt.subplots(figsize=(5, 8))
    im = ax.imshow(sub.values, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(METRICS)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.suptitle(f"{movement_label}: Pearson correlation (profile vs metrics)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "06_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return sub


def plot_age_by_activity_facets(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(len(ACTIVITY_ORDER), 3, figsize=(12, 9), sharex=True)
    for i, act in enumerate(ACTIVITY_ORDER):
        sub = df[df["activity_level"] == act]
        for j, metric in enumerate(METRICS):
            ax = axes[i, j]
            _scatter_trend(ax, sub["age"], sub[metric], color=ACTIVITY_COLORS[act])
            ax.axvline(40, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
            if j == 0:
                ax.set_ylabel(f"{act}\n{metric}")
            else:
                ax.set_ylabel(metric)
            if i == len(ACTIVITY_ORDER) - 1:
                ax.set_xlabel("age")
    fig.suptitle(f"{movement_label}: age vs metrics by activity level", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "07_age_by_activity_facets.png", dpi=150)
    plt.close(fig)


def plot_height_weight_vs_metrics(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for row, xcol in enumerate(("height_cm", "weight_kg")):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            for act in ACTIVITY_ORDER:
                sub = df[df["activity_level"] == act]
                _scatter_trend(
                    ax,
                    sub[xcol],
                    sub[metric],
                    color=ACTIVITY_COLORS[act],
                )
            ax.set_xlabel(xcol)
            ax.set_ylabel(metric)
    fig.suptitle(f"{movement_label}: height and weight vs metrics", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "08_height_weight_vs_metrics.png", dpi=150)
    plt.close(fig)


def plot_bmi_stratified_boxplots(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    df = df.copy()
    df["bmi_band"] = np.where(df["bmi"] >= BMI_THRESHOLD, "BMI >= 30", "BMI < 30")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    bands = ["BMI < 30", "BMI >= 30"]
    colors = ["#4c72b0", "#dd8452"]
    for ax, metric in zip(axes, METRICS):
        data = [df.loc[df["bmi_band"] == b, metric].values for b in bands]
        bp = ax.boxplot(data, tick_labels=bands, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.6)
        ax.set_ylabel(metric)
    fig.suptitle(f"{movement_label}: metrics by BMI threshold (30)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "09_bmi_stratified_boxplots.png", dpi=150)
    plt.close(fig)


def plot_anthropometrics_correlation_bars(df: pd.DataFrame, out: Path, movement_label: str) -> None:
    anthro = ("height_cm", "weight_kg", "bmi")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.arange(len(anthro))
    for ax, metric in zip(axes, METRICS):
        vals = [abs(df[a].corr(df[metric])) for a in anthro]
        bars = ax.bar(x, vals, color=["#8172b3", "#937860", "#da8bc3"], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(anthro)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"|corr| with {metric}")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    fig.suptitle(
        f"{movement_label}: anthropometric correlation strength with metrics",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "10_anthropometrics_correlation_bars.png", dpi=150)
    plt.close(fig)


def print_summary(df: pd.DataFrame, corr_sub: pd.DataFrame, movement_label: str) -> None:
    n = len(df)
    print(f"\n=== {movement_label} EDA summary ({n} samples) ===\n")

    for metric in METRICS:
        print(f"Top correlations with {metric}:")
        col_corr = corr_sub[metric].abs().sort_values(ascending=False)
        for name, val in col_corr.head(5).items():
            raw = corr_sub.loc[name, metric]
            print(f"  {name:22s}  r = {raw:+.3f}")
        print()

    print("Anthropometrics (explicit):")
    for metric in METRICS:
        for field in ("height_cm", "weight_kg", "bmi"):
            r = df[field].corr(df[metric])
            print(f"  corr({field}, {metric}) = {r:+.3f}")
    print()

    high_bmi = df[df["bmi"] >= BMI_THRESHOLD]
    low_bmi = df[df["bmi"] < BMI_THRESHOLD]
    print(f"BMI bands: <30: n={len(low_bmi)}, >=30: n={len(high_bmi)}")
    print(f"  mean ROM  BMI<30: {low_bmi['ROM'].mean():.1f} deg   BMI>=30: {high_bmi['ROM'].mean():.1f} deg")
    if len(high_bmi) > 0 and len(low_bmi) > 0:
        print(f"  mean SPEED BMI<30: {low_bmi['SPEED'].mean():.1f}   BMI>=30: {high_bmi['SPEED'].mean():.1f}")
        print(
            f"  mean STABILITY BMI<30: {low_bmi['STABILITY'].mean():.3f}   "
            f"BMI>=30: {high_bmi['STABILITY'].mean():.3f}"
        )
    print()


def run_eda(
    index_path: Path,
    out_dir: Path,
    movement_label: str,
    expected_samples: int = 1000,
) -> None:
    if not index_path.exists():
        raise SystemExit(f"Missing index: {index_path}")

    df = _ensure_activity(pd.read_csv(index_path))
    n = len(df)
    if n < expected_samples * 0.9:
        print(f"Warning: index has {n} rows (expected ~{expected_samples})")

    out_dir.mkdir(parents=True, exist_ok=True)

    plot_distributions(df, out_dir, movement_label)
    plot_age_vs_metrics(df, out_dir, movement_label)
    plot_activity_boxplots(df, out_dir, movement_label)
    plot_bmi_vs_metrics(df, out_dir, movement_label)
    plot_profile_drivers(df, out_dir, movement_label)
    corr_sub = plot_correlation_heatmap(df, out_dir, movement_label)
    plot_age_by_activity_facets(df, out_dir, movement_label)
    plot_height_weight_vs_metrics(df, out_dir, movement_label)
    plot_bmi_stratified_boxplots(df, out_dir, movement_label)
    plot_anthropometrics_correlation_bars(df, out_dir, movement_label)

    print_summary(df, corr_sub, movement_label)
    print(f"Saved 10 figures -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot movement index EDA")
    parser.add_argument(
        "--movement",
        choices=(
            "abduction",
            "adduction",
            "flexion",
            "extension",
            "internal_rotation",
            "external_rotation",
        ),
        default="abduction",
    )
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--expected-samples", type=int, default=1000)
    args = parser.parse_args()

    movement = args.movement
    label_map = {
        "abduction": "Abduction",
        "adduction": "Adduction",
        "flexion": "Flexion",
        "extension": "Extension",
        "internal_rotation": "Internal Rotation",
        "external_rotation": "External Rotation",
    }
    label = label_map.get(movement, movement.replace("_", " ").title())
    index_path = (
        args.index.resolve()
        if args.index
        else Path(f"datasets/{movement}/index.csv").resolve()
    )
    out_dir = (
        args.out.resolve()
        if args.out
        else Path(f"datasets/{movement}/eda").resolve()
    )
    run_eda(index_path, out_dir, label, args.expected_samples)


if __name__ == "__main__":
    main()
