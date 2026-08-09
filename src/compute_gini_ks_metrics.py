"""
compute_gini_ks_metrics.py
===========================
Calcula Gini y Kolmogorov-Smirnov (KS) sobre todas las versiones del modelo
producidas a lo largo del trabajo, generando una tabla comparativa final.

MÉTRICAS REPORTADAS POR MODELO Y ALGORITMO
-------------------------------------------
- AUC ROC (referencia)
- Gini = 2 × AUC - 1
- KS = max |F_1(s) - F_0(s)|  (separación de distribuciones de score)
- Brier score
- TopDecile capture rate
- Lift at top 10%
- Lift at top 20%

INSUMOS
-------
data/baseline_clean_predictions.csv  (modelo A+B)
data/model_final_predictions.csv     (modelo A+B+C, PCA, leakage)
data/model_v2_predictions.csv        (modelo + financieras, leakage)
data/model_final_matched_predictions.csv  (modelo final, cohorte matched)

OUTPUTS
-------
data/all_models_gini_ks.csv          (tabla comparativa final)
data/all_models_gini_ks_report.txt   (interpretación + benchmarks EBA)

USO
---
    python compute_gini_ks_metrics.py
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp


DATA = Path("data")
OUT_TABLE = DATA / "all_models_gini_ks.csv"
OUT_REPORT = DATA / "all_models_gini_ks_report.txt"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def compute_ks(y_true, y_proba) -> float:
    """Kolmogorov-Smirnov: max distance between CDFs of class 1 vs class 0 scores."""
    s_pos = y_proba[y_true == 1]
    s_neg = y_proba[y_true == 0]
    if len(s_pos) == 0 or len(s_neg) == 0:
        return np.nan
    return ks_2samp(s_pos, s_neg).statistic


def compute_all_metrics(y_true, y_proba) -> dict:
    """Calcula todas las métricas sobre un conjunto de predicciones."""
    auc = roc_auc_score(y_true, y_proba)
    gini = 2 * auc - 1
    ks = compute_ks(y_true, y_proba)
    brier = brier_score_loss(y_true, y_proba)

    # Ordenamiento por score descendente
    df = pd.DataFrame({"y": y_true, "score": y_proba}).sort_values(
        "score", ascending=False
    ).reset_index(drop=True)
    n = len(df)
    n_pos = int(df["y"].sum())
    base_rate = n_pos / n if n > 0 else 0

    top10 = df.head(int(n * 0.10))
    top20 = df.head(int(n * 0.20))

    capture_10 = top10["y"].sum() / n_pos if n_pos > 0 else 0
    lift_10 = top10["y"].mean() / base_rate if base_rate > 0 else 0
    lift_20 = top20["y"].mean() / base_rate if base_rate > 0 else 0

    return {
        "AUC_ROC": auc,
        "Gini": gini,
        "KS": ks,
        "Brier": brier,
        "TopDecile_Capture": capture_10,
        "Lift_10pct": lift_10,
        "Lift_20pct": lift_20,
    }


# ==============================================================================
# 1. CARGAR Y PROCESAR CADA MODELO
# ==============================================================================

section("1. PROCESAMIENTO DE MODELOS")

# Mapeo: (archivo, etiqueta, columnas de probas)
MODELS = [
    ("baseline_clean_predictions.csv", "Baseline (A+B)",
     ("y_proba_logit", "y_proba_rf")),
    ("model_final_predictions.csv", "model_final (A+B+C, PCA) [con leakage]",
     ("y_proba_logit", "y_proba_rf")),
    ("model_v2_predictions.csv", "model_v2 (+ financieras) [con leakage]",
     ("y_proba_logit", "y_proba_rf")),
    ("model_final_matched_predictions.csv", "model_FINAL_matched",
     ("y_proba_logit", "y_proba_rf")),
]

rows = []
for filename, label, (col_logit, col_rf) in MODELS:
    path = DATA / filename
    if not path.exists():
        print(f"\n  ⚠ NO encontrado: {filename}")
        continue

    df = pd.read_csv(path)
    y_true = df["y_true"].astype(int).values

    print(f"\n  {label}: {len(df):,} predicciones")

    for algo, col in [("Logit", col_logit), ("RF", col_rf)]:
        if col not in df.columns:
            print(f"    ⚠ Falta columna {col}")
            continue
        y_proba = df[col].astype(float).values
        m = compute_all_metrics(y_true, y_proba)
        m["model"] = label
        m["algorithm"] = algo
        rows.append(m)

        print(f"    {algo:6s}: AUC={m['AUC_ROC']:.4f}  Gini={m['Gini']:.4f}  "
              f"KS={m['KS']:.4f}  Brier={m['Brier']:.4f}")


# ==============================================================================
# 2. TABLA COMPARATIVA
# ==============================================================================

section("2. TABLA COMPARATIVA FINAL")

result = pd.DataFrame(rows)
cols_order = ["model", "algorithm", "AUC_ROC", "Gini", "KS", "Brier",
               "TopDecile_Capture", "Lift_10pct", "Lift_20pct"]
result = result[cols_order]
result.to_csv(OUT_TABLE, index=False)

print(f"\n{result.round(4).to_string(index=False)}")
print(f"\n  → {OUT_TABLE}")


# ==============================================================================
# 3. INTERPRETACIÓN CON BENCHMARKS DE LA INDUSTRIA
# ==============================================================================

section("3. INTERPRETACIÓN")

report = []
report.append("=" * 74)
report.append("INTERPRETACIÓN DE GINI Y KS — BENCHMARKS DE LA INDUSTRIA")
report.append("=" * 74)
report.append("")
report.append("RANGOS DE REFERENCIA PARA GINI (EBA Guidelines, Banco de España):")
report.append("  > 0,60  → excelente   (modelos top de banca europea)")
report.append("  0,40-0,60 → bueno     (estándar industrial)")
report.append("  0,20-0,40 → aceptable")
report.append("  < 0,20  → pobre / no apto para producción")
report.append("")
report.append("RANGOS DE REFERENCIA PARA KS (industria de credit scoring):")
report.append("  > 0,40  → muy bueno")
report.append("  0,30-0,40 → bueno")
report.append("  0,20-0,30 → aceptable")
report.append("  < 0,20  → débil")
report.append("")
report.append("=" * 74)
report.append("RESULTADOS DEL MODELO FINAL MATCHED")
report.append("=" * 74)
report.append("")

final = result[result["model"] == "model_FINAL_matched"]
if len(final) > 0:
    for _, row in final.iterrows():
        gini = row["Gini"]
        ks = row["KS"]
        # Clasificación cualitativa
        if gini > 0.60:
            gini_q = "EXCELENTE (top banca europea)"
        elif gini > 0.40:
            gini_q = "BUENO (estándar industrial)"
        elif gini > 0.20:
            gini_q = "ACEPTABLE"
        else:
            gini_q = "POBRE"

        if ks > 0.40:
            ks_q = "MUY BUENO"
        elif ks > 0.30:
            ks_q = "BUENO"
        elif ks > 0.20:
            ks_q = "ACEPTABLE"
        else:
            ks_q = "DÉBIL"

        report.append(f"  {row['algorithm']}:")
        report.append(f"    Gini = {gini:.4f}  →  {gini_q}")
        report.append(f"    KS   = {ks:.4f}  →  {ks_q}")
        report.append(f"    AUC  = {row['AUC_ROC']:.4f}")
        report.append(f"    Top-decile capture: {row['TopDecile_Capture']:.1%}")
        report.append(f"    Lift @ top 10%: {row['Lift_10pct']:.2f}×")
        report.append("")

report.append("=" * 74)
report.append("CONTEXTO COMPARATIVO")
report.append("=" * 74)
report.append("")
report.append("Trayectoria del Gini a lo largo del trabajo:")
for label in [m[1] for m in MODELS]:
    sub = result[result["model"] == label]
    if len(sub) == 0:
        continue
    rf_row = sub[sub["algorithm"] == "RF"]
    if len(rf_row) > 0:
        g = rf_row.iloc[0]["Gini"]
        report.append(f"  {label:50s} → Gini (RF) = {g:.4f}")
report.append("")

with open(OUT_REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\n".join(report))
print(f"\n  → {OUT_REPORT}")

print(f"""

==========================================================================
  COMPLETADO
==========================================================================
""")
