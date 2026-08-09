"""
build_features_AB.py
=====================
Feature engineering Grupo A + B (incluye 4 variables Tier 1 adicionales).

VARIABLES CONSTRUIDAS
---------------------
Grupo A (directo desde el dataset y CSVs base):
    - is_emi, is_small (dummies derivadas de license_type)
    - regime_dummy (ya está, validado)
    - permissions_count (ya está)
    - permissions_total_historic (ya está)
    - years_authorized
    - recent_authorization_flag (binaria, umbral <3 años)
    - regulatory_categories_count (TIER 1 nuevo)

Grupo B (cálculo derivado):
    - license_complexity_index = log(1+permissions_count) + 2*is_emi
    - age_gap (years entre ch_incorporation y status_effective)
    - ch_active_years
    - permission_history_volatility (TIER 1 nuevo)
    - ch_company_type_clean (TIER 1 nuevo: dummy)
    - incorporation_to_authorization_lag_bucket (TIER 1 nuevo: categórica)
    - ch_data_missing (flag para 89 revoked sin match CH)

FILTROS APLICADOS
-----------------
Muestra de modelado restringida a 2.978 firmas:
  - 2.889 matched (con info CH completa)
  - 89 revoked-unmatched (y_event=1 inequívoco, ch_data_missing=1)

OUTPUTS
-------
data/dataset_step2_features.csv  - todas las 3.445 firmas con features
data/dataset_step2_modeling.csv  - subset de modelado (2.978 firmas)
data/feature_summary.csv         - estadísticas descriptivas para informe TFM

USO
---
    python build_features_AB.py

DEPENDENCIAS
------------
    pandas numpy
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

INPUT_STEP1 = Path("data/dataset_step1.csv")
INPUT_PSD_PERMS = Path("data/fca_raw/psd_permissions_by_firm.csv")
INPUT_EMI_PERMS = Path("data/fca_raw/emoney_permissions_by_firm.csv")

OUTPUT_FULL = Path("data/dataset_step2_features.csv")
OUTPUT_MODEL = Path("data/dataset_step2_modeling.csv")
OUTPUT_SUMMARY = Path("data/feature_summary.csv")

# Fecha de corte (la fecha de descarga del FCA snapshot)
CUTOFF_DATE = pd.Timestamp("2026-04-25")

RECENT_AUTH_THRESHOLD_YEARS = 3  # umbral del Hito 3, mantenido


def section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


# ==============================================================================
# 1. CARGA Y PARSEO DE FECHAS
# ==============================================================================

section("1. CARGA DE DATOS")

print(f"\n[1.1] Leyendo {INPUT_STEP1}...")
df = pd.read_csv(INPUT_STEP1, low_memory=False)
print(f"      {len(df):,} filas × {len(df.columns)} columnas")

print(f"\n[1.2] Parseando fechas...")
for col in ["status_effective_date", "ch_incorporation_date", "ch_dissolution_date"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        cov = df[col].notna().mean()
        print(f"      {col}: {df[col].notna().sum():,} no-NaT ({cov:.1%})")


# ==============================================================================
# 2. VARIABLES GRUPO A — DERIVADAS DIRECTAS
# ==============================================================================

section("2. GRUPO A: VARIABLES DERIVADAS DIRECTAS")

print("\n[2.1] is_emi (1 si AEMI o SEMI)")
df["is_emi"] = df["license_type"].isin(["AEMI", "SEMI"]).astype(int)
print(f"      is_emi=1: {df['is_emi'].sum():,} ({df['is_emi'].mean():.1%})")

print("\n[2.2] is_small (1 si SPI o SEMI)")
df["is_small"] = df["license_type"].isin(["SPI", "SEMI"]).astype(int)
print(f"      is_small=1: {df['is_small'].sum():,} ({df['is_small'].mean():.1%})")

print("\n[2.3] Cross-tab license_type × is_emi × is_small")
print(df.groupby("license_type")[["is_emi", "is_small"]].agg(["count", "sum"]).to_string())

# years_authorized
# Para active: hasta CUTOFF_DATE
# Para revoked/cancelled: status_effective_date marca el evento
# Cota inferior: usar status_effective_date - max(ch_incorporation_date, NaT)
# Si no tenemos ch_incorporation, usamos solo status_effective_date como proxy negativo (NaN)
print("\n[2.4] years_authorized (años activos antes del evento o hasta hoy)")
# Para active: end_date = CUTOFF; start_date = status_effective_date
# Para inactive (cancelled/revoked): end_date = status_effective_date; start_date = ch_incorporation_date como proxy
# Si no hay ch_incorporation_date para los inactive, queda NaN
def compute_years_authorized(row):
    end_date = CUTOFF_DATE if row["status_group"] == "active" else row["status_effective_date"]
    start_date = (row["status_effective_date"] if row["status_group"] == "active"
                  else row["ch_incorporation_date"])
    if pd.isna(end_date) or pd.isna(start_date):
        return np.nan
    delta = (end_date - start_date).days / 365.25
    return delta

df["years_authorized"] = df.apply(compute_years_authorized, axis=1)

# Tratamiento de negativos (FCA antes que CH; raro, suele ser data quality issue)
neg_mask = df["years_authorized"] < 0
n_neg = neg_mask.sum()
if n_neg > 0:
    print(f"      ⚠ {n_neg} casos con years_authorized negativo (FCA effective_date < ch_incorp).")
    print(f"        Se setean a 0 con flag negative_years_flag.")
    df["negative_years_flag"] = neg_mask.astype(int)
    df.loc[neg_mask, "years_authorized"] = 0
else:
    df["negative_years_flag"] = 0
print(f"      Distribución (firmas con valor):")
print(df["years_authorized"].describe().to_string())

print("\n[2.5] recent_authorization_flag (1 si years_authorized < 3)")
df["recent_authorization_flag"] = (df["years_authorized"] < RECENT_AUTH_THRESHOLD_YEARS).astype(int)
# Pero para NaN, queremos NaN, no 0:
df.loc[df["years_authorized"].isna(), "recent_authorization_flag"] = np.nan
print(f"      recent_authorization_flag=1: {(df['recent_authorization_flag']==1).sum():,}")
print(f"      recent_authorization_flag=0: {(df['recent_authorization_flag']==0).sum():,}")
print(f"      NaN                        : {df['recent_authorization_flag'].isna().sum():,}")


# ==============================================================================
# 3. VARIABLE TIER 1: regulatory_categories_count (Grupo A nuevo)
# ==============================================================================

section("3. TIER 1: regulatory_categories_count")

print("\n[3.1] Cargando archivos de permisos por firma para extraer categorías...")
psd_perms = pd.read_csv(INPUT_PSD_PERMS, low_memory=False)
emi_perms = pd.read_csv(INPUT_EMI_PERMS, low_memory=False)

# Eliminar columna informativa "Data listed here..."
for d in (psd_perms, emi_perms):
    d.columns = [c.strip() for c in d.columns]

psd_perms = psd_perms.loc[:, ~psd_perms.columns.str.contains("Data listed here", case=False, na=False)]
emi_perms = emi_perms.loc[:, ~emi_perms.columns.str.contains("Data listed here", case=False, na=False)]

print(f"      PSD perms: {len(psd_perms):,} filas | columnas: {list(psd_perms.columns)}")
print(f"      EMI perms: {len(emi_perms):,} filas | columnas: {list(emi_perms.columns)}")

# Normalizar y filtrar solo activos
psd_perms["FRN"] = psd_perms["FRN"].astype(str).str.strip()
emi_perms["FRN"] = emi_perms["FRN"].astype(str).str.strip()
psd_perms["active_bool"] = psd_perms["Active"].astype(str).str.lower() == "true"
emi_perms["active_bool"] = emi_perms["Active"].astype(str).str.lower() == "true"

all_perms = pd.concat([psd_perms, emi_perms], ignore_index=True)
all_perms_active = all_perms[all_perms["active_bool"]]

print(f"\n[3.2] Categorías únicas presentes en los datos:")
print(all_perms["Category"].value_counts(dropna=False).to_string())

# Conteo de categorías distintas por FRN (sobre permisos activos)
cat_counts = (
    all_perms_active.groupby("FRN")["Category"]
    .nunique()
    .reset_index(name="regulatory_categories_count")
)
cat_counts["FRN"] = cat_counts["FRN"].astype(str).str.strip()
df["frn"] = df["frn"].astype(str).str.strip()

df = df.merge(cat_counts, left_on="frn", right_on="FRN", how="left").drop(columns=["FRN"])
df["regulatory_categories_count"] = df["regulatory_categories_count"].fillna(0).astype(int)

print(f"\n[3.3] regulatory_categories_count - distribución:")
print(df["regulatory_categories_count"].value_counts().sort_index().to_string())
print(f"      Mean: {df['regulatory_categories_count'].mean():.2f}")
print(f"      Por license_type:")
print(df.groupby("license_type")["regulatory_categories_count"].describe()[["mean", "min", "max"]].to_string())


# ==============================================================================
# 4. GRUPO B — VARIABLES DERIVADAS POR CÁLCULO
# ==============================================================================

section("4. GRUPO B: VARIABLES DERIVADAS")

print("\n[4.1] license_complexity_index = log(1 + permissions_count) + 2 * is_emi")
df["license_complexity_index"] = np.log1p(df["permissions_count"]) + 2 * df["is_emi"]
print(f"      Distribución:")
print(df["license_complexity_index"].describe().to_string())
print(f"      Por license_type (mean):")
print(df.groupby("license_type")["license_complexity_index"].mean().to_string())

print("\n[4.2] age_gap = años entre ch_incorporation_date y status_effective_date")
df["age_gap"] = (
    (df["status_effective_date"] - df["ch_incorporation_date"]).dt.days / 365.25
)
n_neg_gap = (df["age_gap"] < 0).sum()
print(f"      Cobertura: {df['age_gap'].notna().sum():,} ({df['age_gap'].notna().mean():.1%})")
print(f"      Negativos (CH posterior a FCA): {n_neg_gap}")
print(f"      Distribución (no-NaN):")
print(df["age_gap"].describe().to_string())

print("\n[4.3] ch_active_years = años desde incorporación hasta hoy o disolución")
def compute_ch_active_years(row):
    if pd.isna(row["ch_incorporation_date"]):
        return np.nan
    end_date = row["ch_dissolution_date"] if pd.notna(row["ch_dissolution_date"]) else CUTOFF_DATE
    return (end_date - row["ch_incorporation_date"]).days / 365.25

df["ch_active_years"] = df.apply(compute_ch_active_years, axis=1)
print(f"      Cobertura: {df['ch_active_years'].notna().sum():,} ({df['ch_active_years'].notna().mean():.1%})")
print(f"      Distribución (no-NaN):")
print(df["ch_active_years"].describe().to_string())


# ==============================================================================
# 5. TIER 1: permission_history_volatility
# ==============================================================================

section("5. TIER 1: permission_history_volatility")

print("\n[5.1] permission_history_volatility = (historic - active) / historic")
print("      Captura rotación de licencias: cuántos permisos han sido añadidos y eliminados")
df["permission_history_volatility"] = np.where(
    df["permissions_total_historic"] > 0,
    (df["permissions_total_historic"] - df["permissions_count"]) / df["permissions_total_historic"],
    0.0,
)
print(f"      Distribución:")
print(df["permission_history_volatility"].describe().to_string())
print(f"\n      Por status_group (mean):")
print(df.groupby("status_group")["permission_history_volatility"].mean().to_string())
print(f"\n      Hipótesis: firmas en distress o con cambios de modelo deberían tener volatility mayor.")


# ==============================================================================
# 6. TIER 1: ch_company_type_clean
# ==============================================================================

section("6. TIER 1: ch_company_type_clean")

print("\n[6.1] ch_company_type - distribución cruda:")
print(df["ch_company_type"].value_counts(dropna=False).head(15).to_string())

# Bucketing en 4 categorías significativas
def bucket_company_type(t: str) -> str:
    if pd.isna(t) or str(t).strip() == "":
        return "missing"
    t = str(t).lower()
    if t in ("ltd", "private-limited-guarant-nsc", "private-limited-guarant-nsc-limited-exemption"):
        return "private_ltd"
    if t == "plc":
        return "plc"
    if "llp" in t or "partnership" in t:
        return "llp_or_partnership"
    if "oversea" in t or "overseas" in t:
        return "overseas"
    if "unlimited" in t:
        return "unlimited"
    return "other"

df["ch_company_type_clean"] = df["ch_company_type"].apply(bucket_company_type)
print(f"\n[6.2] ch_company_type_clean - distribución bucketed:")
print(df["ch_company_type_clean"].value_counts().to_string())


# ==============================================================================
# 7. TIER 1: incorporation_to_authorization_lag_bucket
# ==============================================================================

section("7. TIER 1: incorporation_to_authorization_lag_bucket")

print("\n[7.1] Bucketing del age_gap en 5 categorías interpretativas:")
print("      • 'pre_incorporation' : age_gap < 0 (FCA antes que CH, raro)")
print("      • 'simultaneous'      : 0 <= age_gap < 1 año (firma creada para licenciarse)")
print("      • 'fast_pivot'        : 1 <= age_gap < 3 años (pivote rápido al regulado)")
print("      • 'mid_lag'           : 3 <= age_gap < 7 años")
print("      • 'mature_entry'      : age_gap >= 7 años (empresa madura entrando al sector)")

def bucket_age_gap(g):
    if pd.isna(g):
        return "missing"
    if g < 0:
        return "pre_incorporation"
    if g < 1:
        return "simultaneous"
    if g < 3:
        return "fast_pivot"
    if g < 7:
        return "mid_lag"
    return "mature_entry"

df["incorporation_to_authorization_lag_bucket"] = df["age_gap"].apply(bucket_age_gap)
print(f"\n[7.2] Distribución:")
print(df["incorporation_to_authorization_lag_bucket"].value_counts().to_string())

print(f"\n[7.3] Tasa de y_event por bucket (preview):")
print(df.groupby("incorporation_to_authorization_lag_bucket").agg(
    n=("y_event", "size"),
    y_event_rate=("y_event", "mean"),
).round(3).to_string())


# ==============================================================================
# 8. FLAG ch_data_missing
# ==============================================================================

section("8. FLAG ch_data_missing")

print("\n[8.1] ch_data_missing = 1 si la firma NO tiene info CH (no matched)")
df["ch_data_missing"] = (~df["matched"]).astype(int)
print(f"      ch_data_missing=1: {df['ch_data_missing'].sum():,}")
print(f"      Por status_group:")
print(df.groupby("status_group")["ch_data_missing"].sum().to_string())


# ==============================================================================
# 9. CONSTRUCCIÓN DE LA MUESTRA DE MODELADO
# ==============================================================================

section("9. MUESTRA DE MODELADO (restringida)")

# Criterio acordado: matched + revoked-unmatched (porque y_event=1 es inequívoco para revoked)
modeling_mask = df["matched"] | (df["status_group"] == "revoked")
df_model = df[modeling_mask].copy()

print(f"\n[9.1] Aplicando filtro: matched OR (status_group == 'revoked')")
print(f"      Universo total       : {len(df):,}")
print(f"      Excluidos            : {(~modeling_mask).sum():,}")
print(f"      Muestra de modelado  : {len(df_model):,}")

print(f"\n[9.2] Composición de la muestra de modelado:")
print(f"      Matched              : {df_model['matched'].sum():,}")
print(f"      Revoked unmatched    : {((~df_model['matched']) & (df_model['status_group']=='revoked')).sum():,}")

print(f"\n[9.3] Y_event en la muestra de modelado:")
print(f"      y_revoked    : {df_model['y_revoked'].sum():,} ({df_model['y_revoked'].mean():.1%})")
print(f"      y_event      : {df_model['y_event'].sum():,} ({df_model['y_event'].mean():.1%})")
print(f"      y_exit_broad : {df_model['y_exit_broad'].sum():,} ({df_model['y_exit_broad'].mean():.1%})")


# ==============================================================================
# 10. RESUMEN ESTADÍSTICO PARA INFORME TFM
# ==============================================================================

section("10. RESUMEN ESTADÍSTICO POR FEATURE")

continuous_features = [
    "permissions_count", "permissions_total_historic", "regulatory_categories_count",
    "years_authorized", "license_complexity_index", "age_gap", "ch_active_years",
    "permission_history_volatility",
]

binary_features = [
    "is_emi", "is_small", "recent_authorization_flag", "ch_data_missing",
    "negative_years_flag",
]

categorical_features = [
    "license_type", "regime", "status_group", "ch_company_type_clean",
    "incorporation_to_authorization_lag_bucket",
]

print("\n[10.1] Continuas (en muestra de modelado):")
desc = df_model[continuous_features].describe().T
desc["missing_pct"] = df_model[continuous_features].isna().mean()
print(desc.round(3).to_string())

print("\n[10.2] Binarias (rate=1):")
for c in binary_features:
    rate = df_model[c].mean()
    n_miss = df_model[c].isna().sum()
    print(f"      {c:35s} rate=1: {rate:.3f}   missing: {n_miss}")

print("\n[10.3] Categóricas (top categorías):")
for c in categorical_features:
    print(f"\n      {c}:")
    vc = df_model[c].value_counts(dropna=False).head(8)
    for k, v in vc.items():
        print(f"        {k!s:35s}: {v:>5,} ({v/len(df_model):.1%})")

# Guardar resumen tabular
desc_save = desc.copy()
desc_save["variable"] = desc_save.index
desc_save = desc_save[["variable", "count", "mean", "std", "min", "50%", "max", "missing_pct"]]
desc_save.to_csv(OUTPUT_SUMMARY, index=False)
print(f"\n      → Resumen continuas guardado en {OUTPUT_SUMMARY}")


# ==============================================================================
# 11. CORRELACIONES — DETECCIÓN DE REDUNDANCIAS
# ==============================================================================

section("11. CORRELACIONES ENTRE VARIABLES NUEVAS")

corr_features = [
    "permissions_count", "permissions_total_historic", "regulatory_categories_count",
    "license_complexity_index", "permission_history_volatility",
    "years_authorized", "age_gap", "ch_active_years",
    "is_emi", "is_small",
]
corr = df_model[corr_features].corr().round(2)
print(corr.to_string())

print(f"\n[11.1] Correlaciones |r| > 0.7 (potencial redundancia):")
high_corr = []
for i in range(len(corr_features)):
    for j in range(i+1, len(corr_features)):
        v1, v2 = corr_features[i], corr_features[j]
        r = corr.loc[v1, v2]
        if abs(r) > 0.7:
            high_corr.append((v1, v2, r))
            print(f"      {v1} ↔ {v2} : {r:+.2f}")
if not high_corr:
    print("      (ninguna)")


# ==============================================================================
# 12. EXPORTACIÓN
# ==============================================================================

section("12. EXPORTACIÓN")

# Reordenar columnas: identificadores → originales → derivadas
id_cols = ["frn", "firm_name"]
original_cols = [c for c in df.columns if c in [
    "license_type_raw", "status_effective_date", "sub_status", "regime",
    "status_group", "license_type", "permissions_count", "permissions_list",
    "permissions_total_historic", "trading_names", "previous_names", "postcode",
    "matched", "match_tier", "match_score", "match_via_name", "needs_review",
    "ch_company_number", "ch_name", "ch_postcode", "ch_company_status",
    "ch_company_status_detail", "ch_incorporation_date", "ch_dissolution_date",
    "ch_company_type", "ch_jurisdiction", "ch_sic_codes", "n_candidates",
    "failure_reason", "y_revoked", "y_exit_broad", "ch_in_distress", "y_event",
    "cancellation_with_active_ch",
]]
derived_cols = [c for c in df.columns if c not in id_cols + original_cols]

df = df[id_cols + original_cols + derived_cols]
df_model = df_model[id_cols + original_cols + derived_cols]

df.to_csv(OUTPUT_FULL, index=False)
df_model.to_csv(OUTPUT_MODEL, index=False)

print(f"\n      ✓ Dataset completo (3.445 firmas) → {OUTPUT_FULL}")
print(f"        Columnas: {len(df.columns)}")
print(f"      ✓ Muestra de modelado ({len(df_model):,} firmas) → {OUTPUT_MODEL}")
print(f"      ✓ Resumen estadístico               → {OUTPUT_SUMMARY}")

print(f"\n{'=' * 72}")
print("  FEATURE ENGINEERING GRUPO A+B COMPLETADO")
print(f"{'=' * 72}\n")
print("Próximo paso: revisar 'feature_summary.csv' y validar distribuciones,")
print("luego avanzar al modelado baseline (Logit + RF) o a Grupo C.\n")
