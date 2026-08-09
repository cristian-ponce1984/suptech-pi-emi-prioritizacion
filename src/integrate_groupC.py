"""
integrate_groupC.py
====================
Integración del Grupo C al dataset principal + PCA de governance.

ENTRADAS
--------
- data/dataset_step2_features.csv (universo completo con Grupo A+B)
- data/ch_officers_features.csv
- data/ch_pscs_features.csv
- data/ch_filings_features.csv

PROCESO
-------
1) Merge de las 3 fuentes de Grupo C sobre dataset_step2_features.
2) Transformaciones acordadas:
     log_director_changes_3y = log(1 + director_changes_3y)
     log_late_filings_count  = log(1 + late_filings_count)
     late_filings_rate       = late_filings_count / accounts_filings_count  (0 si no aplica)
     flag_no_filings         = 1 si total_filings == 0  (9 firmas, todas branches BR*)
3) PCA con 2 índices separados (opción A acordada):
     governance_size_index          = PC1 sobre cluster "tamaño organizativo"
                                       (6 vars: director_count, director_total_historic,
                                                total_officers, nationality_diversity,
                                                log_director_changes_3y, total_filings)
     governance_concentration_index = PC1 sobre cluster "concentración de control"
                                       (2 vars: psc_count, psc_top3_control_pct)
   Filings de compliance entran DIRECTAS (no PCA): log_late_filings_count, late_filings_rate
4) Salidas: dataset completo + reporte PCA con loadings y varianza explicada.

DECISIONES METODOLÓGICAS
------------------------
- PCA solo sobre matched (n=2.889). Para las 89 revoked-unmatched los índices
  van como NaN; el flag ch_data_missing del Grupo A+B ya las identifica.
- Standard scaler aplicado a las variables ANTES del PCA (paso obligatorio
  cuando las variables tienen escalas distintas).
- Reportamos loadings de PC1 para cada bloque para defender la interpretación
  ante el tribunal.

OUTPUTS
-------
data/dataset_step3_features.csv      - todas las 3.445 firmas con features integradas
data/dataset_step3_modeling.csv      - subset matched (2.889 firmas) para modelado
data/pca_governance_size_loadings.csv      - loadings PC1 del bloque tamaño
data/pca_governance_concentration_loadings.csv - loadings PC1 del bloque concentración
data/pca_governance_report.txt       - reporte completo con varianza explicada

USO
---
    python integrate_groupC.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

DATA = Path("data")
IN_STEP2 = DATA / "dataset_step2_features.csv"
IN_OFFICERS = DATA / "ch_officers_features.csv"
IN_PSCS = DATA / "ch_pscs_features.csv"
IN_FILINGS = DATA / "ch_filings_features.csv"

OUT_FEATURES = DATA / "dataset_step3_features.csv"
OUT_MODELING = DATA / "dataset_step3_modeling.csv"
OUT_PCA_SIZE = DATA / "pca_governance_size_loadings.csv"
OUT_PCA_CONC = DATA / "pca_governance_concentration_loadings.csv"
OUT_PCA_REPORT = DATA / "pca_governance_report.txt"

# Bloques (decisión de la Opción A)
PCA_SIZE_VARS = [
    "director_count",
    "director_total_historic",
    "total_officers",
    "nationality_diversity",
    "log_director_changes_3y",
    "total_filings",
]

PCA_CONCENTRATION_VARS = [
    "psc_count",
    "psc_top3_control_pct",
]

# Variables compliance que NO entran en PCA, van directas al modelado
COMPLIANCE_DIRECT_VARS = [
    "log_late_filings_count",
    "late_filings_rate",
    "accounts_filings_count",
    "flag_no_filings",
]


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# 1. CARGA Y MERGE
# ==============================================================================

section("1. CARGA DE INSUMOS")

print(f"[1.1] Leyendo {IN_STEP2}...")
df = pd.read_csv(IN_STEP2, low_memory=False)
print(f"      {len(df):,} filas × {len(df.columns)} columnas")

print(f"\n[1.2] Leyendo CSVs Grupo C...")
off = pd.read_csv(IN_OFFICERS)
pscs = pd.read_csv(IN_PSCS)
fil = pd.read_csv(IN_FILINGS)
print(f"      Officers: {len(off):,} | PSCs: {len(pscs):,} | Filings: {len(fil):,}")

# Tipos consistentes para merge
df["frn"] = df["frn"].astype(str).str.strip()
off["frn"] = off["frn"].astype(str).str.strip()
pscs["frn"] = pscs["frn"].astype(str).str.strip()
fil["frn"] = fil["frn"].astype(str).str.strip()

print(f"\n[1.3] Haciendo merge LEFT (preservamos 3.445 firmas)...")
df = df.merge(off.drop(columns=["ch_company_number"], errors="ignore"),
              on="frn", how="left")
df = df.merge(pscs.drop(columns=["ch_company_number"], errors="ignore"),
              on="frn", how="left")
df = df.merge(fil.drop(columns=["ch_company_number"], errors="ignore"),
              on="frn", how="left")

n_matched = df["matched"].sum()
print(f"      Tras merge: {len(df):,} filas × {len(df.columns)} columnas")
print(f"      Con datos CH: {n_matched:,}")
print(f"      Sin datos CH (NaN): {len(df) - n_matched:,}")


# ==============================================================================
# 2. TRANSFORMACIONES (logs, ratios, flags)
# ==============================================================================

section("2. TRANSFORMACIONES")

print("\n[2.1] log_director_changes_3y = log(1 + director_changes_3y)")
df["log_director_changes_3y"] = np.log1p(df["director_changes_3y"].fillna(0))
print(f"      Distribución:")
print(f"        mean: {df['log_director_changes_3y'].mean():.3f}")
print(f"        std : {df['log_director_changes_3y'].std():.3f}")
print(f"        max : {df['log_director_changes_3y'].max():.3f}  "
      f"(vs raw max {df['director_changes_3y'].max():.0f})")

print("\n[2.2] log_late_filings_count = log(1 + late_filings_count)")
df["log_late_filings_count"] = np.log1p(df["late_filings_count"].fillna(0))
print(f"      Distribución:")
print(f"        mean: {df['log_late_filings_count'].mean():.3f}")
print(f"        std : {df['log_late_filings_count'].std():.3f}")

print("\n[2.3] late_filings_rate = late_filings_count / accounts_filings_count")
print("      (0 cuando accounts_filings_count == 0)")
df["late_filings_rate"] = np.where(
    (df["accounts_filings_count"].notna()) & (df["accounts_filings_count"] > 0),
    df["late_filings_count"] / df["accounts_filings_count"],
    0
)
print(f"      Distribución:")
print(f"        mean: {df['late_filings_rate'].mean():.3f}")
print(f"        std : {df['late_filings_rate'].std():.3f}")
print(f"        max : {df['late_filings_rate'].max():.3f}")

print("\n[2.4] flag_no_filings = 1 si total_filings == 0 (esperado: 9 branches BR*)")
df["flag_no_filings"] = (
    (df["total_filings"].notna()) & (df["total_filings"] == 0)
).astype(int)
print(f"      n: {df['flag_no_filings'].sum()}")


# ==============================================================================
# 3. PCA — DOS BLOQUES SEPARADOS
# ==============================================================================

section("3. PCA — GOVERNANCE")

# Para el PCA usamos solo matched (donde tenemos datos CH)
mask_matched = df["matched"] == True
print(f"\n[3.0] PCA aplicado solo a firmas matched (n={mask_matched.sum()}).")
print(f"      Para no-matched los índices se asignan como NaN.")
print(f"      Standardización (Z-score) ANTES del PCA — paso obligatorio.")


def fit_pca_block(block_vars: list[str], block_name: str, df_block: pd.DataFrame):
    """
    Aplica PCA sobre block_vars. Devuelve:
      - Series con scores de PC1 (alineada con df_block.index)
      - DataFrame de loadings con interpretación
      - Reporte detallado (str)
    """
    # Subset y verificación de NaN
    X = df_block[block_vars].copy()
    n_missing = X.isna().any(axis=1).sum()
    if n_missing > 0:
        print(f"      ⚠ {n_missing} filas con algún NaN; imputadas con mediana.")
        X = X.fillna(X.median())

    # Standardización
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA completo (para reportar todos los eigenvalues)
    pca = PCA(n_components=len(block_vars))
    pca.fit(X_scaled)

    # Reporte de varianza explicada
    var_exp = pca.explained_variance_ratio_
    cum_var = np.cumsum(var_exp)

    report_lines = [
        f"--- PCA: {block_name} ---",
        f"Variables ({len(block_vars)}): {', '.join(block_vars)}",
        f"n: {len(X)}",
        "",
        "Varianza explicada por componente:",
    ]
    for i, (v, c) in enumerate(zip(var_exp, cum_var)):
        report_lines.append(
            f"  PC{i+1}: λ={pca.explained_variance_[i]:.3f}  "
            f"var={v*100:.1f}%  cum={c*100:.1f}%"
        )

    # Loadings de PC1 (vector de coeficientes que multiplica cada variable estandarizada)
    pc1_loadings = pca.components_[0]
    # Convención: si la mayoría de loadings son negativos, invertimos el signo
    # para que PC1 tenga interpretación direccional positiva.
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

    report_lines += ["", "Loadings de PC1 (ordenados por |loading|):"]
    for _, r in loadings_df.iterrows():
        report_lines.append(f"  {r['variable']:30s}: {r['PC1_loading']:+.4f}")
    if sign_flipped:
        report_lines.append("  (signo de PC1 invertido para interpretación direccional)")

    # Calcular scores PC1 sobre los datos reales (no estandarizados al final;
    # el score viene del scaled, que es lo correcto)
    pc1_scores = pca.transform(X_scaled)[:, 0]
    if sign_flipped:
        pc1_scores = -pc1_scores

    return pd.Series(pc1_scores, index=df_block.index), loadings_df, "\n".join(report_lines)


# --- PCA bloque 1: Tamaño organizativo ---
print(f"\n[3.1] PCA bloque 'governance_size' ({len(PCA_SIZE_VARS)} variables)")
size_scores, size_loadings, size_report = fit_pca_block(
    PCA_SIZE_VARS, "governance_size_index", df[mask_matched]
)
df.loc[mask_matched, "governance_size_index"] = size_scores.values
print(size_report)
size_loadings.to_csv(OUT_PCA_SIZE, index=False)
print(f"\n      → {OUT_PCA_SIZE}")

# --- PCA bloque 2: Concentración de control ---
print(f"\n[3.2] PCA bloque 'governance_concentration' ({len(PCA_CONCENTRATION_VARS)} variables)")
conc_scores, conc_loadings, conc_report = fit_pca_block(
    PCA_CONCENTRATION_VARS, "governance_concentration_index", df[mask_matched]
)
df.loc[mask_matched, "governance_concentration_index"] = conc_scores.values
print(conc_report)
conc_loadings.to_csv(OUT_PCA_CONC, index=False)
print(f"\n      → {OUT_PCA_CONC}")

# Reporte global guardado a TXT
with open(OUT_PCA_REPORT, "w", encoding="utf-8") as f:
    f.write("PCA — REPORTE METODOLÓGICO PARA TFM\n")
    f.write("=" * 70 + "\n\n")
    f.write("Decisión metodológica:\n")
    f.write("  Aplicación de PCA siguiendo el feedback del Hito 3 (Freixas).\n")
    f.write("  La exploración inicial de la matriz de correlaciones reveló dos\n")
    f.write("  dimensiones latentes ortogonales en el bloque governance:\n")
    f.write("    - Tamaño organizativo (officers + filings totales)\n")
    f.write("    - Concentración de control (PSCs)\n")
    f.write("  Se construyeron dos índices PCA separados en lugar de uno único,\n")
    f.write("  para preservar la información de ambas dimensiones.\n\n")
    f.write(size_report + "\n\n")
    f.write(conc_report + "\n\n")
    f.write("Variables de compliance NO entran en PCA:\n")
    f.write(f"  {', '.join(COMPLIANCE_DIRECT_VARS)}\n")
    f.write("  Razón: ortogonalidad con governance (correlaciones <0.3) y mayor\n")
    f.write("  interpretabilidad como variables directas en el modelo.\n")
print(f"\n      → {OUT_PCA_REPORT}")


# ==============================================================================
# 4. CORRELACIONES POST-PCA CON y_event
# ==============================================================================

section("4. CORRELACIONES POST-PCA CON y_event")

# Subset matched para verificar correlaciones
m = df[mask_matched]

print("\n[4.1] Correlación de los índices PCA con y_event:")
for v in ["governance_size_index", "governance_concentration_index"]:
    r = m[[v, "y_event"]].corr().iloc[0, 1]
    print(f"  {v:35s}: r = {r:+.3f}")

print("\n[4.2] Correlación de variables compliance directas con y_event:")
for v in COMPLIANCE_DIRECT_VARS:
    if v in m.columns:
        r = m[[v, "y_event"]].corr().iloc[0, 1]
        print(f"  {v:35s}: r = {r:+.3f}")

print("\n[4.3] Recordatorio - features Grupo A+B principales:")
for v in ["regulatory_categories_count", "is_small", "years_authorized"]:
    r = m[[v, "y_event"]].corr().iloc[0, 1]
    print(f"  {v:35s}: r = {r:+.3f}")


# ==============================================================================
# 5. EXPORTACIÓN
# ==============================================================================

section("5. EXPORTACIÓN")

print(f"\n[5.1] dataset_step3_features.csv (universo completo)")
df.to_csv(OUT_FEATURES, index=False)
print(f"      {len(df):,} filas × {len(df.columns)} columnas → {OUT_FEATURES}")

print(f"\n[5.2] dataset_step3_modeling.csv (subset matched, listo para modelado)")
df_model = df[df["matched"] == True].copy()
df_model.to_csv(OUT_MODELING, index=False)
print(f"      {len(df_model):,} filas × {len(df_model.columns)} columnas → {OUT_MODELING}")


# ==============================================================================
# 6. RESUMEN FINAL
# ==============================================================================

section("RESUMEN")

print(f"""
Universo total           : {len(df):,} firmas (3.445)
Muestra de modelado      : {len(df_model):,} firmas (matched)
Tasa y_event en modelado : {df_model['y_event'].mean():.1%}

Variables NUEVAS construidas (Grupo C):
  - governance_size_index           (PCA: {len(PCA_SIZE_VARS)} variables → PC1)
  - governance_concentration_index  (PCA: {len(PCA_CONCENTRATION_VARS)} variables → PC1)
  - log_late_filings_count          (log de late_filings_count)
  - late_filings_rate               (ratio normalizado por accounts)
  - accounts_filings_count          (cruda)
  - flag_no_filings                 (9 branches sin filings)
  - log_director_changes_3y         (intermedia, también en PCA size)

Outputs en data/:
  ✓ dataset_step3_features.csv  - universo completo
  ✓ dataset_step3_modeling.csv  - subset matched
  ✓ pca_governance_size_loadings.csv
  ✓ pca_governance_concentration_loadings.csv
  ✓ pca_governance_report.txt   - reporte metodológico para TFM

Próximo paso: construir modelo completo (Logit + RF) usando A+B+C, comparar
con baseline_clean (A+B), reportar cambios de AUC y nuevas significancias.
""")
