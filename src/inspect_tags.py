"""
inspect_tags.py - Inspecciona los tags de ixbrl_tag_frequency.csv
"""
import pandas as pd

freq = pd.read_csv("data/ixbrl_tag_frequency.csv")

print("=== Tags 51-150 ===")
print(freq.iloc[50:150].to_string(index=False))
print()

print("=== Buscando Revenue/Turnover/Sales/Income/Assets/ProfitLoss ===")
for kw in ["Revenue", "Turnover", "Sales", "Income", "Assets", "ProfitLoss"]:
    mask = freq["tag_name"].str.contains(kw, case=False, na=False)
    print(f"--- {kw} ---")
    print(freq[mask].head(15).to_string(index=False))
    print()
