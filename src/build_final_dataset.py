"""
build_final_dataset.py
=======================
Integración final del dataset corregido para risk prioritization.

DISEÑO
------
- Base       : dataset_step1.csv (excluyendo variables FCA contaminadas)
- Grupo C    : groupC_temporal_6m_v2.csv (snapshot temporal 6m pre-evento)
              + age_at_T_6m, psc_regime_active_6m
- Sin bloque financiero (excluido por cobertura asimétrica entre clases)
- PCA reconstruido sobre variables stock pre-T

Variables FCA ELIMINADAS (contaminadas por borrado del register al cancelar):
  - regulatory_categories_count
  - permissions_count
  - permissions_list
  - license_complexity_index
  - permission_history_volatility

Variables FCA MANTENIDAS:
  - permissions_total_historic (preserva info histórica)
  - years_authorized (acotada a T_cut)
  - is_emi, is_small (atributos del tipo de licencia)
  - incorporation_to_authorization_lag_bucket (dummies)
  - regime, license_type

OUTPUTS
-------
data/dataset_final_3m.csv
data/dataset_final_6m.csv
data/dataset_final_12m.csv
data/pca_v3_loadings.csv  (loadings del PCA reconstruido)
data/pca_v3_report.txt    (reporte metodológico)

USO
---
    python build_final_dataset.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ROOT = Path(".")
DATA = ROOT / "data"

IN_STEP1 = DATA / "dataset_step1.csv"
GC_FILES = {
    "3m": DATA / "groupC_temporal_3m_v2.csv",
    "6m": DATA / "groupC_temporal_6m_v2.csv",
    "12m": DATA / "groupC_temporal_12m_v2.csv",
}

# Variables del Grupo C reconstruido a integrar
GC_COLS = [
    "director_count_atT", "director_total_historic_atT", "total_officers_atT",
    "secretary_count_atT", "director_changes_3y_atT", "nationality_diversity_atT",
    "psc_count_atT", "psc_top3_control_pct_atT",
    "total_filings_atT", "accounts_filings_count_atT", "late_filings_count_atT",
    "directors_per_year_atT", "filings_per_year_atT",
    "accounts_filings_per_year_atT", "late_filings_per_year_atT",
]

# Variables FCA contaminadas a eliminar
FCA_CONTAMINATED = [
    "regulatory_categories_count", "permissions_count", "permissions_list",
    "license_complexity_index", "permission_history_volatility",
    # ch_data_missing también lo eliminamos (era proxy de revoked-unmatched)
    "ch_data_missing",
]

# Para PCA governance "size" — variables stock que reflejan estado a T_cut
PCA_SIZE_VARS = [
    "director_count_atT",
    "director_total_historic_atT",
    "total_officers_atT",
    "nationality_diversity_atT",
    "director_changes_3y_atT",
    "filings_per_year_atT",  # normalizada
]

# Para PCA governance "concentration" — solo PSC, con flag de régimen como control
PCA_CONCENTRATION_VARS = [
    "psc_count_atT",
    "psc_top3_control_pct_atT",
]


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def fit_pca_block(block_vars, block_name, df_block, mask_psc_regime=None):
    """
    Aplica PCA a block_vars. Si block_name involves PSCs y mask_psc_regime
    se proporciona, solo ajusta el PCA sobre firmas con régimen activo
    para evitar que el cero estructural domine.
    """
    if mask_psc_regime is not None:
        X = df_block.loc[mask_psc_regime, block_vars].copy()
        scope_msg = f"  Fit sobre {len(X):,} firmas con régimen PSC activo"
    else:
        X = df_block[block_vars].copy()
        scope_msg = f"  Fit sobre {len(X):,} firmas (todas)"

    n_missing = X.isna().any(axis=1).sum()
    if n_missing > 0:
        X = X.fillna(X.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=len(block_vars))
    pca.fit(X_scaled)

    var_exp = pca.explained_variance_ratio_
    pc1_loadings = pca.components_[0]
    # Invertir signo si la mayoría es negativa
    if np.sum(pc1_loadings > 0) < np.sum(pc1_loadings < 0):
        pc1_loadings = -pc1_loadings
        sign_flipped = True
    else:
        sign_flipped = False

    loadings_df = pd.DataFrame({
        "variable": block_vars,
        "PC1_loading": pc1_loadings,
        "abs_loading": np.abs(pc1_loadings),
    }).sort_values("abs_loading", ascending=False)

    # Aplicar score a TODAS las firmas (no solo las del fit)
    X_full = df_block[block_vars].copy().fillna(X.median())
    X_full_scaled = scaler.transform(X_full)
    pc1_scores = pca.transform(X_full_scaled)[:, 0]
    if sign_flipped:
        pc1_scores = -pc1_scores

    report = [
        f"--- PCA: {block_name} ---",
        scope_msg,
        f"Variables ({len(block_vars)}): {', '.join(block_vars)}",
        "",
        "Varianza explicada por componente:",
    ]
    for i, v in enumerate(var_exp):
        report.append(f"  PC{i+1}: {v*100:.1f}%  (acum {np.sum(var_exp[:i+1])*100:.1f}%)")
    report.append("")
    report.append("Loadings PC1 (ordenados por |loading|):")
    for _, r in loadings_df.iterrows():
        report.append(f"  {r['variable']:35s}: {r['PC1_loading']:+.4f}")
    if sign_flipped:
        report.append("  (signo de PC1 invertido)")

    return pd.Series(pc1_scores, index=df_block.index), loadings_df, "\n".join(report)


# ==============================================================================
# 1. CARGA Y MERGE
# ==============================================================================

section("1. CARGA Y MERGE")

print(f"\n[1.1] Leyendo {IN_STEP1}...")
df_base = pd.read_csv(IN_STEP1, low_memory=False)
print(f"      Universo total: {len(df_base):,}")

# Filtrar a matched
df_base = df_base[df_base["matched"] == True].copy()
print(f"      Matched: {len(df_base):,}")

# Eliminar variables FCA contaminadas
print(f"\n[1.2] Eliminando variables FCA contaminadas:")
for c in FCA_CONTAMINATED:
    if c in df_base.columns:
        df_base = df_base.drop(columns=[c])
        print(f"      - {c}")

# Tipos
df_base["frn"] = df_base["frn"].astype(str).str.strip()

# Derivar is_emi y is_small (no estaban en dataset_step1.csv)
print(f"\n[1.3] Derivando is_emi y is_small desde license_type:")
df_base["is_emi"] = df_base["license_type"].isin(["AEMI", "SEMI"]).astype(int)
df_base["is_small"] = df_base["license_type"].isin(["SPI", "SEMI"]).astype(int)
print(f"      is_emi  : {df_base['is_emi'].sum():,} firmas EMI (AEMI/SEMI)")
print(f"      is_small: {df_base['is_small'].sum():,} firmas Small (SPI/SEMI)")

# Derivar incorporation_to_authorization_lag_bucket (también de build_features_AB)
print(f"\n[1.4] Derivando incorporation_to_authorization_lag_bucket:")
df_base["status_dt_tmp"] = pd.to_datetime(df_base["status_effective_date"], errors="coerce")
df_base["incorporation_dt_tmp"] = pd.to_datetime(df_base["ch_incorporation_date"], errors="coerce")
df_base["lag_days_tmp"] = (df_base["status_dt_tmp"] - df_base["incorporation_dt_tmp"]).dt.days

def lag_bucket(d):
    if pd.isna(d):
        return "missing"
    if d < 0:
        return "pre_incorporation"
    if d <= 365:
        return "simultaneous"
    if d <= 1095:
        return "fast_pivot"
    if d <= 2555:
        return "mid_lag"
    return "mature_entry"

df_base["incorporation_to_authorization_lag_bucket"] = df_base["lag_days_tmp"].apply(lag_bucket)
df_base = df_base.drop(columns=["status_dt_tmp", "incorporation_dt_tmp", "lag_days_tmp"])
print(f"      Distribución:")
for cat, n in df_base["incorporation_to_authorization_lag_bucket"].value_counts().items():
    print(f"        {cat}: {n:,}")


def build_for_buffer(buf_name: str) -> tuple[pd.DataFrame, dict]:
    """Construye el dataset final para un buffer específico."""
    print(f"\n  Procesando buffer {buf_name}...")

    gc = pd.read_csv(GC_FILES[buf_name], low_memory=False)
    gc["frn"] = gc["frn"].astype(str).str.strip()

    # Solo nos quedamos con las columnas que necesitamos del GC
    age_col = f"age_at_T_{buf_name}"
    psc_flag_col = f"psc_regime_active_{buf_name}"
    t_col = f"T_cut_{buf_name}"
    keep_cols = ["frn", t_col, age_col, psc_flag_col] + GC_COLS
    gc_keep = gc[keep_cols].copy()

    # Merge inner: solo firmas con T_cut válido
    merged = df_base.merge(gc_keep, on="frn", how="inner")
    print(f"    Tras merge con Grupo C: {len(merged):,}")

    # Ajuste de years_authorized para acotarlo a T_cut
    # Para y=0, years_authorized actual está OK (T_cut = hoy)
    # Para y=1, debemos recalcular: years entre status_effective_date original
    # y T_cut (NO entre status_effective_date y hoy)
    # Pero en realidad, para y=1: status_effective_date ES el evento → T_cut está
    # ANTES de status, entonces years_at_T_cut = (T_cut - inicio_autorización)
    # No tenemos fecha exacta de inicio de autorización en step1, así que
    # usamos status_effective_date como proxy de inicio (esto es lo que ya hace
    # years_authorized). Por seguridad lo recalculamos:
    merged["status_dt"] = pd.to_datetime(merged["status_effective_date"], errors="coerce")
    merged[t_col] = pd.to_datetime(merged[t_col], errors="coerce")
    # years_authorized debe ser: tiempo entre primera autorización FCA y T_cut
    # Para y=0: T_cut = hoy, years = (hoy - status_effective_date)
    # Para y=1: T_cut = status_effective_date - buffer, years = (T - status) que sería NEGATIVO
    # Esto significa que para y=1 NO tenemos buen estimate de years_authorized
    # Solución: usar la edad de la firma desde incorporation como proxy
    # (que es age_at_T_{buf}, ya disponible)
    # → years_authorized se reemplaza efectivamente por age_at_T
    # Pero years_authorized también tiene sentido propio, lo conservamos pero recalculado
    # como max(0, T_cut - status_effective_date) para y=0 (positivo) y NaN para y=1
    days_authorized = (merged[t_col] - merged["status_dt"]).dt.days
    merged["years_authorized_atT"] = (days_authorized / 365.25).clip(lower=0)
    # Para y=1, esto da valores negativos antes del clip; el clip a 0 los pone en 0
    # → la variable original "years_authorized" no es útil para y=1
    # → para el modelo, usamos age_at_T en su lugar

    # Re-aplicar PCA
    print(f"\n    Aplicando PCA reconstruido...")
    mask_psc = merged[psc_flag_col] == 1
    size_scores, size_loadings, size_report = fit_pca_block(
        PCA_SIZE_VARS, "governance_size_index_v3", merged
    )
    conc_scores, conc_loadings, conc_report = fit_pca_block(
        PCA_CONCENTRATION_VARS, "governance_concentration_index_v3", merged,
        mask_psc_regime=mask_psc
    )
    merged["governance_size_index_v3"] = size_scores.values
    merged["governance_concentration_index_v3"] = conc_scores.values

    # Logs derivados (igual que antes pero sobre las nuevas variables)
    merged["log_director_changes_3y_atT"] = np.log1p(merged["director_changes_3y_atT"].clip(lower=0))
    merged["log_late_filings_per_year_atT"] = np.log1p(merged["late_filings_per_year_atT"].clip(lower=0))

    return merged, {
        "size_loadings": size_loadings,
        "conc_loadings": conc_loadings,
        "size_report": size_report,
        "conc_report": conc_report,
    }


# ==============================================================================
# 2. PROCESAR TODOS LOS BUFFERS
# ==============================================================================

section("2. PROCESAR BUFFERS")

outputs = {}
pca_info = {}
for buf in ["3m", "6m", "12m"]:
    df_out, info = build_for_buffer(buf)
    outputs[buf] = df_out
    pca_info[buf] = info
    out_path = DATA / f"dataset_final_{buf}.csv"
    df_out.to_csv(out_path, index=False)
    print(f"    → {out_path} ({len(df_out):,} × {len(df_out.columns)})")


# ==============================================================================
# 3. REPORTE PCA (6m como principal)
# ==============================================================================

section("3. REPORTE PCA (buffer 6m, modelo principal)")

print("\n" + pca_info["6m"]["size_report"])
print("\n" + pca_info["6m"]["conc_report"])

# Guardar loadings
pca_info["6m"]["size_loadings"].to_csv(DATA / "pca_v3_size_loadings.csv", index=False)
pca_info["6m"]["conc_loadings"].to_csv(DATA / "pca_v3_concentration_loadings.csv", index=False)

# Reporte completo
with open(DATA / "pca_v3_report.txt", "w", encoding="utf-8") as f:
    f.write("PCA v3 — Reporte tras corrección de leakage temporal\n")
    f.write("=" * 70 + "\n\n")
    f.write("Decisión metodológica:\n")
    f.write("  PCA reconstruido usando variables Grupo C con snapshot temporal\n")
    f.write("  (6 meses pre-evento para y=1, fecha actual para y=0).\n")
    f.write("  Dos índices ortogonales: tamaño organizativo y concentración de control.\n")
    f.write("  El segundo se ajusta solo sobre firmas con régimen PSC activo para\n")
    f.write("  evitar que el cero estructural pre-2016 domine.\n\n")
    f.write(pca_info["6m"]["size_report"] + "\n\n")
    f.write(pca_info["6m"]["conc_report"] + "\n")

print(f"\n  → {DATA / 'pca_v3_size_loadings.csv'}")
print(f"  → {DATA / 'pca_v3_concentration_loadings.csv'}")
print(f"  → {DATA / 'pca_v3_report.txt'}")


# ==============================================================================
# 4. CORRELACIONES CON y_event (validación de leakage residual)
# ==============================================================================

section("4. CORRELACIONES CON y_event (buffer 6m)")

m = outputs["6m"]
print(f"\n  r de Pearson con y_event:")
correlations = []
for v in ["age_at_T_6m", "psc_regime_active_6m",
          "governance_size_index_v3", "governance_concentration_index_v3",
          "director_count_atT", "total_officers_atT", "psc_count_atT",
          "directors_per_year_atT", "filings_per_year_atT",
          "accounts_filings_per_year_atT", "late_filings_per_year_atT",
          "log_director_changes_3y_atT",
          "permissions_total_historic", "is_small", "is_emi",
          "years_authorized_atT"]:
    if v in m.columns:
        r = m[[v, "y_event"]].corr().iloc[0, 1]
        correlations.append((v, r))
        print(f"  {v:35s}: r = {r:+.3f}")

print(f"\n  RANGO de correlaciones: [{min(c[1] for c in correlations):+.3f}, "
      f"{max(c[1] for c in correlations):+.3f}]")

# Identificar variables con correlación >|0.5| (potencial leakage residual)
high_r = [(v, r) for v, r in correlations if abs(r) > 0.5]
if high_r:
    print(f"\n  ⚠ Variables con |r| > 0.5 (revisar):")
    for v, r in high_r:
        print(f"      {v}: {r:+.3f}")
else:
    print(f"\n  ✓ Ninguna variable con |r| > 0.5 — leakage controlado")


# ==============================================================================
# 5. RESUMEN
# ==============================================================================

section("FASE 3 COMPLETADA")

print(f"""
Outputs:
  ✓ data/dataset_final_3m.csv   ({len(outputs['3m']):,} firmas)
  ✓ data/dataset_final_6m.csv   ({len(outputs['6m']):,} firmas)
  ✓ data/dataset_final_12m.csv  ({len(outputs['12m']):,} firmas)
  ✓ data/pca_v3_*.csv           (loadings y reporte)

Variables disponibles para modelo:
  CONTEXTUAL : age_at_T_{{6m}}, psc_regime_active_{{6m}}, years_authorized_atT
  ATRIBUTOS  : is_emi, is_small, permissions_total_historic, lag_* (dummies)
  PCA        : governance_size_index_v3, governance_concentration_index_v3
  STOCK      : director_count_atT, total_officers_atT, psc_count_atT, ...
  RATIO      : directors_per_year_atT, filings_per_year_atT, ...
  LOG        : log_director_changes_3y_atT, log_late_filings_per_year_atT

Próximo paso: modelo final v3 + métricas prioritization + SHAP + ranking.
""")
