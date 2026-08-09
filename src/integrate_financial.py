"""
integrate_financial.py
=======================
Integra las variables financieras (financial_features.csv) al dataset
principal (dataset_step3_modeling.csv).

DISEÑO
------
- Carga dataset_step3_modeling.csv (2.889 firmas, A+B+C)
- Merge LEFT con financial_features.csv (1.610 firmas con datos iXBRL)
- Para las firmas SIN datos financieros: imputación por mediana de license_type
- Flag financial_data_missing=1 para las imputadas
- ELIMINA asset_growth_yoy (cobertura solo 6%, no utilizable)

VARIABLES FINANCIERAS FINALES (6)
---------------------------------
- total_assets_log
- equity_log
- equity_ratio
- profit_loss_positive_flag
- financial_stress_proxy
- financial_data_missing (flag)

OUTPUTS
-------
data/dataset_step4_features.csv   - universo completo (3.445)
data/dataset_step4_modeling.csv   - subset matched (2.889)

USO
---
    python integrate_financial.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(".")
DATA = ROOT / "data"

IN_STEP3_FEATURES = DATA / "dataset_step3_features.csv"
IN_STEP3_MODELING = DATA / "dataset_step3_modeling.csv"
IN_FINANCIAL = DATA / "financial_features.csv"

OUT_FEATURES = DATA / "dataset_step4_features.csv"
OUT_MODELING = DATA / "dataset_step4_modeling.csv"

# Variables financieras a integrar (sin asset_growth_yoy)
FINANCIAL_VARS = [
    "total_assets_log",
    "equity_log",
    "equity_ratio",
    "profit_loss_positive_flag",
    "financial_stress_proxy",
]


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {IN_STEP3_FEATURES}...")
df_full = pd.read_csv(IN_STEP3_FEATURES, low_memory=False)
print(f"      {len(df_full):,} filas × {len(df_full.columns)} cols (universo)")

print(f"\n[1.2] Leyendo {IN_STEP3_MODELING}...")
df_model = pd.read_csv(IN_STEP3_MODELING, low_memory=False)
print(f"      {len(df_model):,} filas × {len(df_model.columns)} cols (matched)")

print(f"\n[1.3] Leyendo {IN_FINANCIAL}...")
fin = pd.read_csv(IN_FINANCIAL, low_memory=False)
print(f"      {len(fin):,} firmas con datos financieros")


# ==============================================================================
# 2. PREPARAR FINANCIAL FEATURES PARA MERGE
# ==============================================================================

section("2. PREPARAR FINANCIAL FEATURES")

# Tipos consistentes para merge
df_full["frn"] = df_full["frn"].astype(str).str.strip()
df_model["frn"] = df_model["frn"].astype(str).str.strip()
fin["frn"] = fin["frn"].astype(str).str.strip()

# Verificar las variables que vamos a usar
missing_vars = [v for v in FINANCIAL_VARS if v not in fin.columns]
if missing_vars:
    raise ValueError(f"Faltan variables en financial_features: {missing_vars}")

# Subset solo con frn + variables finales
fin_subset = fin[["frn"] + FINANCIAL_VARS].copy()

# Eliminar duplicados de FRN si existen (por seguridad)
n_before = len(fin_subset)
fin_subset = fin_subset.drop_duplicates(subset="frn", keep="first")
if len(fin_subset) < n_before:
    print(f"\n      ⚠ Removidos {n_before - len(fin_subset)} duplicados de FRN")

print(f"\n      Variables financieras a integrar: {FINANCIAL_VARS}")


# ==============================================================================
# 3. MERGE + FLAG
# ==============================================================================

section("3. MERGE + FLAG financial_data_missing")


def merge_and_flag(base_df: pd.DataFrame, label: str) -> pd.DataFrame:
    merged = base_df.merge(fin_subset, on="frn", how="left")
    # Crear flag de missing ANTES de imputar
    merged["financial_data_missing"] = merged[FINANCIAL_VARS[0]].isna().astype(int)
    n_with = (merged["financial_data_missing"] == 0).sum()
    n_without = (merged["financial_data_missing"] == 1).sum()
    print(f"\n      {label}: {len(merged):,} filas")
    print(f"        Con datos financieros : {n_with:,} ({n_with/len(merged):.1%})")
    print(f"        Sin datos (NaN)       : {n_without:,} ({n_without/len(merged):.1%})")
    return merged


print(f"\n[3.1] Merge sobre universo completo (3.445):")
df_full_merged = merge_and_flag(df_full, "Universo")

print(f"\n[3.2] Merge sobre subset matched (2.889):")
df_model_merged = merge_and_flag(df_model, "Matched")


# ==============================================================================
# 4. IMPUTACIÓN POR MEDIANA DE LICENSE_TYPE
# ==============================================================================

section("4. IMPUTACIÓN POR MEDIANA DE LICENSE_TYPE")


def impute_by_license_type(df: pd.DataFrame, label: str) -> pd.DataFrame:
    print(f"\n      [{label}]")
    for v in FINANCIAL_VARS:
        n_missing_before = df[v].isna().sum()
        if n_missing_before == 0:
            continue
        # Imputar con mediana del grupo license_type
        df[v] = df.groupby("license_type")[v].transform(
            lambda x: x.fillna(x.median())
        )
        # Si aún quedan NaN (license_type entero sin datos), mediana global
        if df[v].isna().any():
            global_med = df[v].median()
            n_global = df[v].isna().sum()
            df[v] = df[v].fillna(global_med)
            print(f"      {v:35s}: {n_missing_before} imputados "
                  f"({n_missing_before - n_global} por license_type, "
                  f"{n_global} con mediana global)")
        else:
            print(f"      {v:35s}: {n_missing_before} imputados por license_type")
    return df


df_full_merged = impute_by_license_type(df_full_merged, "Universo")
df_model_merged = impute_by_license_type(df_model_merged, "Matched")


# ==============================================================================
# 5. SANIDAD POST-IMPUTACIÓN
# ==============================================================================

section("5. SANIDAD POST-IMPUTACIÓN")

print(f"\n      Distribución variables financieras (post-imputación, matched):")
for v in FINANCIAL_VARS + ["financial_data_missing"]:
    s = df_model_merged[v]
    nan_count = s.isna().sum()
    print(f"      {v:35s}: n={s.notna().sum():>4}  "
          f"NaN={nan_count}  mean={s.mean():+.3f}  std={s.std():.3f}  "
          f"min={s.min():+.3f}  max={s.max():+.3f}")


# ==============================================================================
# 6. CORRELACIONES PRELIMINARES CON y_event
# ==============================================================================

section("6. CORRELACIONES PRELIMINARES CON y_event")

print(f"\n      r de Pearson con y_event:")
for v in FINANCIAL_VARS + ["financial_data_missing"]:
    r = df_model_merged[[v, "y_event"]].corr().iloc[0, 1]
    print(f"      {v:35s}: r = {r:+.3f}")


# ==============================================================================
# 7. EXPORTACIÓN
# ==============================================================================

section("7. EXPORTACIÓN")

df_full_merged.to_csv(OUT_FEATURES, index=False)
print(f"\n      → {OUT_FEATURES}")
print(f"         {len(df_full_merged):,} filas × {len(df_full_merged.columns)} cols")

df_model_merged.to_csv(OUT_MODELING, index=False)
print(f"\n      → {OUT_MODELING}")
print(f"         {len(df_model_merged):,} filas × {len(df_model_merged.columns)} cols")


# ==============================================================================
# 8. RESUMEN
# ==============================================================================

section("RESUMEN")

cov_pct = (df_model_merged["financial_data_missing"] == 0).mean()
print(f"""
Universo total          : {len(df_full_merged):,} firmas
Muestra de modelado     : {len(df_model_merged):,} firmas
Cobertura financiera    : {cov_pct:.1%} con datos extraídos
                          {1-cov_pct:.1%} imputados con mediana license_type

Variables nuevas Step 4:
  - total_assets_log
  - equity_log
  - equity_ratio
  - profit_loss_positive_flag
  - financial_stress_proxy
  - financial_data_missing (flag)

Próximo paso: build_model_v2.py para entrenar Logit + RF con A+B+C+financieras
y comparar con model_final (sin iXBRL).
""")
