"""Scientific-style plots in Russian for EDA and experiment comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ASPECTS, FIGURES_DIR, TEXT_COLUMN, ensure_directories

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def _save(fig: plt.Figure, name: str) -> Path:
    ensure_directories()
    try:
        from src import runtime

        fig_dir = Path(runtime.get("figures"))
    except Exception:
        fig_dir = FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_score_distributions(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, aspect in zip(axes.ravel(), ASPECTS):
        s = df[f"{aspect}_score"].dropna()
        ax.hist(s, bins=np.arange(-0.5, 11.5, 1), color="#4C72B0", edgecolor="white")
        ax.set_title(f"Аспект: {aspect}")
        ax.set_xlabel("Исходная оценка")
        ax.set_ylabel("Частота")
        ax.set_xticks(range(0, 11))
    fig.suptitle("Распределение исходных оценок по аспектам")
    fig.tight_layout()
    return _save(fig, "eda_score_distributions")


def plot_detection_balance(df: pd.DataFrame) -> Path:
    rows = []
    for aspect in ASPECTS:
        s = df[f"{aspect}_detection"].dropna().astype(int)
        for cls, name in [(0, "не упомянут"), (1, "упомянут")]:
            rows.append({"aspect": aspect, "class": name, "count": int((s == cls).sum())})
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=plot_df, x="aspect", y="count", hue="class", ax=ax)
    ax.set_title("Баланс классов детекции упоминания")
    ax.set_xlabel("Аспект")
    ax.set_ylabel("Число отзывов")
    fig.tight_layout()
    return _save(fig, "eda_detection_balance")


def plot_sentiment_balance(df: pd.DataFrame) -> Path:
    rows = []
    mapping = {0: "негатив", 1: "нейтраль", 2: "позитив"}
    for aspect in ASPECTS:
        s = df[f"{aspect}_sentiment"].dropna().astype(int)
        for cls, name in mapping.items():
            rows.append({"aspect": aspect, "class": name, "count": int((s == cls).sum())})
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=plot_df, x="aspect", y="count", hue="class", ax=ax)
    ax.set_title("Баланс классов тональности (только упомянутые аспекты)")
    ax.set_xlabel("Аспект")
    ax.set_ylabel("Число отзывов")
    fig.tight_layout()
    return _save(fig, "eda_sentiment_balance")


def plot_text_lengths(df: pd.DataFrame) -> Path:
    chars = df[TEXT_COLUMN].astype(str).str.len()
    tokens = df[TEXT_COLUMN].astype(str).str.split().str.len()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(chars, bins=50, color="#55A868")
    axes[0].set_title("Длина текста (символы)")
    axes[0].set_xlabel("Символы")
    axes[1].hist(tokens, bins=50, color="#C44E52")
    axes[1].set_title("Длина текста (токены по пробелам)")
    axes[1].set_xlabel("Токены")
    for ax in axes:
        ax.set_ylabel("Частота")
    fig.tight_layout()
    return _save(fig, "eda_text_lengths")


def plot_aspect_cooccurrence(df: pd.DataFrame) -> Path:
    mats = np.zeros((len(ASPECTS), len(ASPECTS)), dtype=float)
    dets = {a: df[f"{a}_detection"].fillna(0).astype(int).to_numpy() for a in ASPECTS}
    for i, a in enumerate(ASPECTS):
        for j, b in enumerate(ASPECTS):
            mats[i, j] = np.mean((dets[a] == 1) & (dets[b] == 1))
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        mats,
        annot=True,
        fmt=".2f",
        xticklabels=list(ASPECTS),
        yticklabels=list(ASPECTS),
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("Доля совместного упоминания аспектов")
    fig.tight_layout()
    return _save(fig, "eda_aspect_cooccurrence")


def plot_confusion(cm: list[list[int]], labels: list[str], title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Oranges", ax=ax)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Истина")
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, name)


def plot_method_comparison(rows: list[dict[str, Any]], metric_key: str, title: str, name: str) -> Path:
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot_df, x="method", y=metric_key, hue="aspect", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Метод")
    ax.set_ylabel(metric_key)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return _save(fig, name)


def plot_learning_curve(fractions: list[float], scores: list[float], title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(fractions, scores, marker="o")
    ax.set_xlabel("Доля обучающей выборки")
    ax.set_ylabel("Качество")
    ax.set_title(title)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return _save(fig, name)


def plot_quality_vs_time(rows: list[dict[str, Any]], name: str = "quality_vs_time") -> Path:
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(plot_df["train_sec"], plot_df["primary_score"])
    for _, r in plot_df.iterrows():
        ax.annotate(str(r.get("method", "")), (r["train_sec"], r["primary_score"]), fontsize=7)
    ax.set_xlabel("Время обучения, с")
    ax.set_ylabel("Основная метрика")
    ax.set_title("Компромисс качество / время обучения")
    fig.tight_layout()
    return _save(fig, name)
