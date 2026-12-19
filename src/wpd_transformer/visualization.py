"""Headless-safe publication-quality diagnostic plots saved to disk."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wpd_transformer.backtest import BacktestResult
from wpd_transformer.wavelets import band_labels

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_equity_and_drawdown(
    results: List[BacktestResult],
    output_path: str | Path,
    title: str = "Walk-Forward Out-of-Sample Performance",
) -> Path:
    """Save stacked cumulative equity curve + underwater drawdown chart."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    palette = ["#0f766e", "#2563eb", "#d97706", "#7c3aed", "#dc2626", "#4b5563", "#0284c7", "#6b7280"]
    for i, res in enumerate(results):
        eq = res.equity_df
        if eq.empty:
            continue
        color = palette[i % len(palette)]
        lw = 2.2 if i == 0 else 1.4
        sr = res.metrics.get("Sharpe", 0.0)
        ax1.plot(eq.index, eq["Cum_Strategy"], label=f"{res.name} (SR={sr:.2f})", color=color, linewidth=lw)
        ax2.plot(eq.index, eq["Drawdown"] * 100.0, color=color, linewidth=1.2, alpha=0.85)

    # Benchmark from first result
    if results and not results[0].equity_df.empty:
        b_eq = results[0].equity_df
        bsr = results[0].metrics.get("Benchmark_Sharpe", 0.0)
        ax1.plot(
            b_eq.index,
            b_eq["Cum_Benchmark"],
            label=f"Benchmark (SR={bsr:.2f})",
            color="#111827",
            linestyle="--",
            linewidth=1.5,
            alpha=0.75,
        )

    ax1.set_title(title, fontweight="bold", pad=12)
    ax1.set_ylabel("Cumulative Growth ($1 invested)")
    ax1.legend(loc="best", frameon=True, fontsize=9)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.axhline(0.0, color="#374151", linewidth=0.8)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_model_comparison(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Model & Baseline Comparison (Out-of-Sample)",
) -> Path:
    """Save 2x2 bar comparison of Net/Gross Sharpe, Rank IC, Max Drawdown, and Dir Accuracy."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    models = summary_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.38

    # 1. Sharpe (Net vs Gross)
    ax = axes[0, 0]
    ax.bar(x - width / 2, summary_df["Sharpe(Net)"], width, label="Net Sharpe", color="#0f766e")
    ax.bar(x + width / 2, summary_df["Sharpe(Gross)"], width, label="Gross Sharpe", color="#93c5fd")
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    ax.set_title("Annualized Sharpe Ratio")
    ax.set_xticks(x, models, rotation=20, ha="right")
    ax.legend(fontsize=8)

    # 2. Rank IC
    ax = axes[0, 1]
    colors_ic = ["#0f766e" if v >= 0 else "#dc2626" for v in summary_df["RankIC"]]
    ax.bar(x, summary_df["RankIC"], color=colors_ic, width=0.55)
    ax.axhline(0.0, color="#111827", linewidth=0.8)
    ax.set_title("Spearman Rank IC")
    ax.set_xticks(x, models, rotation=20, ha="right")

    # 3. Max Drawdown
    ax = axes[1, 0]
    ax.bar(x, summary_df["MaxDD%"], color="#f59e0b", width=0.55)
    ax.set_title("Max Drawdown (%)")
    ax.set_xticks(x, models, rotation=20, ha="right")

    # 4. Directional Accuracy
    ax = axes[1, 1]
    ax.bar(x, summary_df["DirAcc%"], color="#6366f1", width=0.55)
    ax.axhline(50.0, color="#dc2626", linestyle="--", linewidth=1.0, label="50% coin flip")
    ax.set_title("Directional Accuracy (%)")
    ax.set_xticks(x, models, rotation=20, ha="right")
    ax.legend(fontsize=8)

    fig.suptitle(title, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_quantile_forecast(
    dates: pd.DatetimeIndex,
    y_true: np.ndarray,
    q_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Probabilistic Forecast (q10-q90 Band vs Realized Target)",
    max_points: int = 180,
) -> Path:
    """Plot realized vol-normalized target against predicted median and 80% interval."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DatetimeIndex(dates)[-max_points:]
    yt = np.asarray(y_true)[-max_points:]
    qp = np.asarray(q_pred)[-max_points:]
    cov = float(np.mean((yt >= qp[:, 0]) & (yt <= qp[:, 2])) * 100.0)

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.fill_between(d, qp[:, 0], qp[:, 2], color="#99f6e4", alpha=0.55, label=f"Predicted 80% PI (cov={cov:.1f}%)")
    ax.plot(d, qp[:, 1], color="#0f766e", linewidth=1.6, label="Predicted q50")
    ax.scatter(d, yt, color="#1f2937", s=14, alpha=0.65, label="Realized target")
    ax.axhline(0.0, color="#6b7280", linestyle=":", linewidth=0.9)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Vol-Normalized Return")
    ax.set_xlabel("Date")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_wavelet_decomposition(
    dates: pd.DatetimeIndex,
    series: np.ndarray,
    bands: np.ndarray,
    output_path: str | Path,
    ticker: str = "Asset",
    level: int = 3,
    max_points: int = 200,
) -> Path:
    """Visualize strictly causal MODWPT frequency packets for a return series."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DatetimeIndex(dates)[-max_points:]
    s = np.asarray(series)[-max_points:]
    b = np.asarray(bands)[-max_points:]
    k = b.shape[1]
    labels = band_labels(level=level)

    fig, axes = plt.subplots(k + 1, 1, figsize=(13, 1.6 * (k + 1)), sharex=True)
    axes[0].plot(d, s, color="#111827", linewidth=1.1)
    axes[0].set_ylabel("Raw", fontsize=8)
    axes[0].set_title(f"{ticker}: Strictly Causal MODWPT Decomposition (Level {level}, Sequency Ordered)", fontweight="bold")

    for i in range(k):
        axes[i + 1].plot(d, b[:, i], color=plt.cm.viridis(i / max(1, k - 1)), linewidth=1.0)
        axes[i + 1].set_ylabel(labels[i] if i < len(labels) else f"B{i}", fontsize=7)
        axes[i + 1].axhline(0.0, color="#9ca3af", linewidth=0.6)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
