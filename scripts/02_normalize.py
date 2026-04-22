import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from rapidfuzz import process, fuzz
from config.settings import TOOL_ALIASES, RAW_DATA_PATH, PROCESSED_DATA_PATH  

CANONICAL_TOOLS = list(set(TOOL_ALIASES.values()))

UNMATCHED_TOOLS = set()

TOOL_ALIASES_LOWER = {k.lower(): v for k, v in TOOL_ALIASES.items()}


# --- 1. NORMALIZATION FUNCTION ---
# First tries exact alias match, then fuzzy match, then returns original if no match found

def normalize_tool(tool_name: str, threshold: int = 90) -> str:
    if pd.isna(tool_name):
        return None # type: ignore

    tool_clean = tool_name.strip()
    tool_lower = tool_clean.lower()

    # exact match
    if tool_lower in TOOL_ALIASES_LOWER:
        return TOOL_ALIASES_LOWER[tool_lower].lower()

    for alias_key in TOOL_ALIASES_LOWER:
        if alias_key in tool_lower:
            return TOOL_ALIASES_LOWER[alias_key].lower()

    # fuzzy match
    match, score, _ = process.extractOne(
        tool_lower,
        CANONICAL_TOOLS,
        scorer=fuzz.token_sort_ratio
    )  # type: ignore

    if score >= threshold:
        return match.lower()

    # unmatched
    UNMATCHED_TOOLS.add(tool_clean)
    return tool_lower

# --- 2. APPLY TO DATAFRAME ---

def normalize_pipeline_tools(df: pd.DataFrame) -> pd.DataFrame:
    def normalize_tools_string(tools_str):
        
        if pd.isna(tools_str):
            return None
        
        tools = [t.strip() for t in tools_str.split("|")]
        normalized = [normalize_tool(t) for t in tools]
        
        return "|".join(normalized)

    df["tools_normalized"] = df["tools"].apply(normalize_tools_string)
    
    return df


# --- 3. MAIN ---

if __name__ == "__main__":
    df = pd.read_csv(RAW_DATA_PATH)

    df_normalized = normalize_pipeline_tools(df)

    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df_normalized.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Saved normalized data to {PROCESSED_DATA_PATH}")

     # report unmatched tools
    if UNMATCHED_TOOLS:
        print("\nTools needing manual review:")
        for tool in sorted(UNMATCHED_TOOLS):
            print(f"  {tool}")
    else:
        print("\nAll tools successfully normalized.")
    
    #print(sorted(set("|".join(df["tools_normalized"]).split("|"))))

