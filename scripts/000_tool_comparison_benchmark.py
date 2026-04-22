import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from pathlib import Path
from config.settings import PROCESSED_DATA_PATH, BENCHMARK_PATH

# --- Load files ---
df = pd.read_csv(PROCESSED_DATA_PATH)          
benchmark = pd.read_csv(BENCHMARK_PATH)   

# --- 1. Extract distinct tools ---
tools = set()

for tool_list in df["tools_normalized"].dropna():
    for tool in tool_list.split("|"):
        tools.add(tool.strip())

tools = sorted(tools)

# --- 2. Normalize benchmark tool names  ---
benchmark["tool"] = benchmark["tool"].str.strip()

# --- 3. Check presence + fields ---
results = []

for tool in tools:
    match = benchmark[benchmark["tool"].str.lower() == tool.lower()]
    
    if match.empty:
        results.append({
            "tool": tool,
            "in_benchmark": False,
            "has_accuracy_metric": False,
            "has_publication": False
        })
    else:
        row = match.iloc[0]
        results.append({
            "tool": tool,
            "in_benchmark": True,
            "has_accuracy_metric": pd.notna(row.get("accuracy_metric")),
            "has_publication": pd.notna(row.get("publication"))
        })

# --- 4. Output ---
result_df = pd.DataFrame(results)

print(result_df.sort_values(by="in_benchmark", ascending=False))
print(tools)
# Optional: save
result_df.to_csv("tool_coverage_check.csv", index=False)