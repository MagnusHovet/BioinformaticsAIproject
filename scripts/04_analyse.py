import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon, spearmanr
from config.settings import SCORED_DATA_PATH, FIGURES_PATH

# ── Style ─────────────────────────────────────────────────────────────

MODEL_COLORS = {
    "anthropic/claude-sonnet-4-6": "#1f77b4",
    "deepseek/deepseek-chat":       "#ff7f0e",
    "google/gemini-2.5-pro":        "#2ca02c",
    "openai/gpt-5.4":               "#d62728",
    "openai/gpt-5.4-mini":          "#9467bd",
}
FALLBACK_COLOR = "#7f7f7f"

RNG = np.random.default_rng(42)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

def _model_color(model):
    return MODEL_COLORS.get(model, FALLBACK_COLOR)

def _save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, name))
    plt.close()

# ── Load + Aggregate ───────────────────────────────────────────────────

def load_data():
    return pd.read_csv(SCORED_DATA_PATH)

def aggregate(df):
    df = df.dropna(subset=["pipeline_accuracy"])

    df_agg = (
        df.groupby(["model", "task", "prompt_type"])
        .agg(
            acc_mean=("pipeline_accuracy", "mean"),
            cit_mean=("pipeline_citations", "mean"),
            n=("pipeline_accuracy", "size")
        )
        .reset_index()
    )
    return df_agg

# ── Fig 1: Prompt effect (paired, task-level) ──────────────────────────

def fig1_prompt_effect(df_agg):
    task_means = (
        df_agg.groupby(["task", "prompt_type"])["acc_mean"]
        .mean()
        .reset_index()
    )

    pivot = task_means.pivot(index="task", columns="prompt_type", values="acc_mean").dropna()

    stat, p = wilcoxon(pivot["naive"], pivot["expert"])

    print(f"[Fig 1] Wilcoxon stat={stat:.3f}, p={p:.4f}")

    fig, ax = plt.subplots(figsize=(5, 5))

    for x, prompt in zip([1, 2], ["naive", "expert"]):
        vals = pivot[prompt]
        jitter = RNG.uniform(-0.05, 0.05, len(vals))
        ax.scatter(np.full(len(vals), x) + jitter, vals, alpha=0.7)

    ax.plot(
        [1, 2],
        [pivot["naive"].mean(), pivot["expert"].mean()],
        marker="D",
        linewidth=2.5,
        label=f"Mean ({pivot['naive'].mean():.2f} → {pivot['expert'].mean():.2f})"
    )

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Naive", "Expert"])
    ax.set_ylabel("Task-averaged accuracy")
    ax.set_title(f"Prompt effect (paired, p={p:.4f})")
    ax.legend()

    _save("fig1_prompt_effect.png")

# ── Fig 2: Model performance (task-balanced) ───────────────────────────

def fig2_model_performance(df_agg):
    model_perf = (
        df_agg.groupby("model")["acc_mean"]
        .agg(["mean", "std"])
        .sort_values("mean")
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    models = model_perf.index.tolist()
    means  = model_perf["mean"]
    stds   = model_perf["std"]

    ax.barh(
        range(len(models)),
        means,
        xerr=stds,
        color=[_model_color(m) for m in models],
        alpha=0.7
    )

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m.split("/")[-1] for m in models])
    ax.set_xlabel("Mean accuracy (across tasks)")
    ax.set_title("Model performance")

    _save("fig2_model_performance.png")

# ── Fig 3: Prompt improvement per model ────────────────────────────────

def fig3_prompt_delta(df_agg):
    pivot = df_agg.pivot_table(
        index=["model", "task"],
        columns="prompt_type",
        values="acc_mean"
    ).dropna()

    pivot["delta"] = pivot["expert"] - pivot["naive"]

    model_delta = pivot.groupby("model")["delta"].agg(["mean", "std"]).sort_values("mean")

    fig, ax = plt.subplots(figsize=(7, 5))

    models = model_delta.index.tolist()

    ax.barh(
        range(len(models)),
        model_delta["mean"],
        xerr=model_delta["std"],
        color=[_model_color(m) for m in models],
        alpha=0.7
    )

    ax.axvline(0, linestyle="--", color="black", alpha=0.5)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([m.split("/")[-1] for m in models])
    ax.set_xlabel("Δ accuracy (expert − naive)")
    ax.set_title("Prompt benefit by model")

    _save("fig3_prompt_delta.png")

# ── Fig 4: Citations vs accuracy (model-level) ─────────────────────────

def fig4_citation_relationship(df_agg):
    model_stats = (
        df_agg.groupby("model")
        .agg(
            acc=("acc_mean", "mean"),
            cit=("cit_mean", "mean")
        )
    )

    corr, p = spearmanr(model_stats["cit"], model_stats["acc"])
    print(f"[Fig 4] Spearman rho={corr:.3f}, p={p:.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))

    for model, row in model_stats.iterrows():
        ax.scatter(
            row["cit"],
            row["acc"],
            color=_model_color(model),
            s=120
        )
        ax.annotate(model.split("/")[-1], (row["cit"], row["acc"]), fontsize=8)

    ax.set_xlabel("Mean citations")
    ax.set_ylabel("Mean accuracy")
    ax.set_title(f"Citations vs performance (ρ={corr:.2f}, p={p:.3f})")

    _save("fig4_citation_vs_accuracy.png")

def fig5_within_model_correlations(df_agg):
    from scipy.stats import spearmanr

    results = []

    for model in sorted(df_agg["model"].unique()):
        sub = df_agg[df_agg["model"] == model]

        # Need at least 3 points for correlation
        if len(sub) < 3:
            continue

        rho, p = spearmanr(sub["cit_mean"], sub["acc_mean"])

        results.append({
            "model": model,
            "rho": rho,
            "p": p
        })

    df_corr = pd.DataFrame(results).sort_values("rho")

    print("\n[Fig 5] Within-model correlations:")
    for _, row in df_corr.iterrows():
        print(f"{row['model']}  rho={row['rho']:.3f}, p={row['p']:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))

    y_pos = np.arange(len(df_corr))

    bars = ax.barh(
        y_pos,
        df_corr["rho"],
        color=[_model_color(m) for m in df_corr["model"]],
        alpha=0.7
    )

    # Add p-value annotations
    for i, (_, row) in enumerate(df_corr.iterrows()):
        ax.text(
            row["rho"] + 0.02 if row["rho"] >= 0 else row["rho"] - 0.02,
            i,
            f"p={row['p']:.2f}",
            va="center",
            fontsize=8
        )

    ax.axvline(0, linestyle="--", color="black", alpha=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.split("/")[-1] for m in df_corr["model"]])
    ax.set_xlabel("Spearman correlation (citations vs accuracy)")
    ax.set_title("Within-model citation–performance relationship")

    _save("fig5_within_model_correlations.png")

# ── Main ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(FIGURES_PATH, exist_ok=True)

    df = load_data()
    df_agg = aggregate(df)

    fig1_prompt_effect(df_agg)
    fig2_model_performance(df_agg)
    fig3_prompt_delta(df_agg)
    fig4_citation_relationship(df_agg)
    fig5_within_model_correlations(df_agg)

    print(f"All figures saved to {FIGURES_PATH}")
    

