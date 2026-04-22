import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config.settings import PROCESSED_DATA_PATH, SCORED_DATA_PATH, BENCHMARK_PATH


# --- 1. JOIN TOOLS AGAINST BENCHMARK ---
def join_benchmarks(df_normalized, df_benchmarks):

    # explode pipe-separated tools into one row per tool
    df_exploded = df_normalized.copy()
    df_exploded["tool"] = df_exploded["tools_normalized"].str.split("|")
    df_exploded = df_exploded.explode("tool")
    df_exploded["tool"] = df_exploded["tool"].str.lower().str.strip()

    # merge using correct column names
    df_merged = df_exploded.merge(
        df_benchmarks[["tool", "accuracy", "citations_norm"]],
        on="tool",
        how="left"
    )

    return df_merged


# --- 2. COMPUTE PIPELINE-LEVEL SCORES ---
def compute_pipeline_scores(df_merged):

    df_scores = (
        df_merged
        .groupby(["model", "task", "prompt_type", "run"])
        .agg({
            "accuracy": "mean",
            "citations_norm": "mean"
        })
        .reset_index()
        .rename(columns={
            "accuracy": "pipeline_accuracy",
            "citations_norm": "pipeline_citations"
        })
    )
    df_scores = df_scores.round({
        "pipeline_accuracy": 5,
        "pipeline_citations": 5
    })

    return df_scores


# --- 3. MAIN ---
if __name__ == "__main__":
    df_normalized = pd.read_csv(PROCESSED_DATA_PATH)

    df_benchmarks = pd.read_csv(BENCHMARK_PATH)

    df_merged = join_benchmarks(df_normalized, df_benchmarks)
    df_scores = compute_pipeline_scores(df_merged)

    os.makedirs(os.path.dirname(SCORED_DATA_PATH), exist_ok=True)
    df_scores.to_csv(SCORED_DATA_PATH, index=False)

    print(df_scores.head())