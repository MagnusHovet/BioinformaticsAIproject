import pandas as pd
import os

# Load data
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

acc_path = os.path.join(ROOT, "data/benchmarks/rawRankSpeedData2005-2020.tsv")
cit_path = os.path.join(ROOT, "data/benchmarks/speed-vs-accuracy-toolInfo2005-2020.tsv")

acc_df = pd.read_csv(acc_path, sep="\t")   # renamed from df1
cit_df = pd.read_csv(cit_path, sep="\t")     # renamed from df2

# --- 1. Normalize tool names ---
def clean_name(x):
    return str(x).strip().lower()

acc_df['method'] = acc_df['method'].apply(clean_name)
cit_df['tool'] = cit_df['tool'].apply(clean_name)

# --- 2. Handle citations + normalize (0-1, rank-based) ---

def extract_max_citations(x):
    if pd.isna(x):
        return None
    try:
        parts = str(x).split(";")
        nums = [int(p.strip()) for p in parts if p.strip().isdigit()]
        return max(nums) if nums else None
    except:
        return None

cit_df['citations'] = cit_df['totalCitations(2020)'].apply(extract_max_citations)

# convert to numeric safely
cit_df['citations'] = pd.to_numeric(cit_df['citations'], errors='coerce')

# rank-based normalization (0–1)
n = cit_df['citations'].notna().sum()

cit_df['citations_norm'] = (
    cit_df['citations']
    .rank(method='average', ascending=True)
    .apply(lambda r: ((r - 1) / (n - 1)))
)

# --- 3. Compute mean accuracy ---
acc_summary = (
    acc_df.groupby('method', as_index=False)['accuracyRank']
    .mean()
    .rename(columns={
        'method': 'tool',
        'accuracyRank': 'accuracy'
    }) #type: ignore
)

# --- 4. Keep only relevant columns ---
cit_summary = cit_df[['tool', 'citations', 'citations_norm']]

# --- 5. Merge ---
merged = pd.merge(acc_summary, cit_summary, on='tool', how='outer')

# --- 6. Save ---
merged.to_csv("tool_benchmark.csv", index=False)