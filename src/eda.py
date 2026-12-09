"""Exploratory data analysis: summary tables and figures from the cleaned data.

Every figure is drawn from the cleaned dataset; nothing is hard-coded.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are written to files
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


def summary(df: pd.DataFrame) -> dict:
    return {
        "phones": int(len(df)),
        "brands": int(df["brand_name"].nunique()),
        "average_price_inr": round(float(df["price"].mean()), 0),
        "median_price_inr": float(df["price"].median()),
        "mcda_candidates": int(df["mcda_eligible"].sum()),
        "share_5g": round(float(df["has_5g"].mean()), 3),
    }


def brand_counts(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    return df["brand_name"].value_counts().head(top).rename_axis("brand").reset_index(name="phones")


def make_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths: list[Path] = []
    mc = df[df["mcda_eligible"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(mc["price"], bins=40, ax=ax)
    ax.set(title="Price distribution (MCDA scope)", xlabel="Price (INR)", ylabel="Phones")
    p = out_dir / "price_distribution.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    bc = brand_counts(df, 12)
    sns.barplot(data=bc, x="phones", y="brand", ax=ax, color="#FF6B00")
    ax.set(title="Phones per brand (top 12)", xlabel="Phones", ylabel="")
    p = out_dir / "brand_distribution.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=mc, x="price", y="cpu_proxy", hue="has_5g", ax=ax, alpha=0.6)
    ax.set(title="Price vs CPU proxy (cores x GHz)", xlabel="Price (INR)", ylabel="CPU proxy")
    p = out_dir / "price_vs_cpu.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=mc, x="ram_capacity", y="price", ax=ax, color="#FFD2B0")
    ax.set(title="Price by RAM (MCDA scope)", xlabel="RAM (GB)", ylabel="Price (INR)")
    p = out_dir / "price_by_ram.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    corr = mc[["price", "ram_capacity", "internal_memory", "battery_capacity", "primary_camera_rear", "cpu_proxy"]].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set(title="Correlation between criteria (MCDA scope)")
    p = out_dir / "correlation.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths
