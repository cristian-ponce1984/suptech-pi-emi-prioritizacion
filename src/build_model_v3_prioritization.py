"""
build_model_v3_prioritization.py
=================================
Modelo final v3 — Risk Prioritization para PI/EMI bajo régimen FCA.

DISEÑO
------
- Marco: risk prioritization, no early-warning prediction
- Métricas principales: top-decile capture rate, lift at K, calibration
- AUC reportado pero NO como métrica primaria
- Doble validación: split aleatorio (referencia) + split temporal estricto
- SHAP sobre RF del split temporal (modelo "real")
- Lista priorizada de firmas active con razones SHAP

ESPECIFICACIÓN PRINCIPAL (buffer 6m)
-------------------------------------
Variables (3 bloques):

[CONTROL]
  - age_at_T_6m
  - psc_regime_active_6m

[ATRIBUTOS FCA]
  - is_emi
  - is_small
  - permissions_total_historic
  - lag_* dummies (incorporation_to_authorization_lag_bucket)

[GOVERNANCE pre-T]
  - governance_size_index_v3
  - governance_concentration_index_v3
  - directors_per_year_atT
  - accounts_filings_per_year_atT
  - late_filings_per_year_atT
  - log_director_changes_3y_atT

EXCLUIDAS
---------
  - years_authorized_atT (construcción tautológica)
  - Bloque financiero (cobertura asimétrica)
  - regulatory_categories_count y derivadas (borradas por FCA al cancelar)

VALIDACIONES
------------
1. Split aleatorio 70/30 (para comparación con modelo v2 anterior)
2. Split temporal estricto:
     Train: firmas con status_effective_date < 2020-01-01 OR active con incorporation < 2018
     Test : firmas con status_effective_date >= 2020-01-01 OR active recientes

MÉTRICAS DE PRIORITIZATION
--------------------------
- AUC ROC (reportado)
- AUC PR
- Brier score
- Top-decile capture rate
- Lift at K (10%, 20%, 30%, 50%)
- Calibration curve

OUTPUTS
-------
data/model_v3_*           - modelo principal buffer 6m
data/model_v3_3m_metrics.csv y model_v3_12m_metrics.csv - sensibilidad
data/shap_v3_*            - análisis SHAP
data/risk_priority_list.csv - ranking de firmas active

USO
---
    python build_model_v3_prioritization.py

DEPENDENCIAS
------------
    pandas numpy scikit-learn matplotlib statsmodels shap
"""

from __future__ import annotations

from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import statsmodels.api as sm


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

DATA = Path("data")
OUTCOME = "y_event"
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

TEMPORAL_SPLIT_DATE = pd.Timestamp("2020-01-01")
ACTIVE_RECENT_INCORPORATION = pd.Timestamp("2018-01-01")

CONTROL_VARS = ["age_at_T_6m", "psc_regime_active_6m"]
ATTR_CONTINUOUS = ["permissions_total_historic"]
ATTR_BINARY = ["is_emi", "is_small"]
GOVERNANCE_VARS = [
    "governance_size_index_v3",
    "governance_concentration_index_v3",
    "directors_per_year_atT",
    "accounts_filings_per_year_atT",
    "late_filings_per_year_atT",
    "log_director_changes_3y_atT",
]

ALL_CONTINUOUS = CONTROL_VARS + ATTR_CONTINUOUS + GOVERNANCE_VARS
ALL_BINARY = ATTR_BINARY

CATEGORICAL_FEATURE = "incorporation_to_authorization_lag_bucket"
CATEGORICAL_BASE = "mature_entry"

# Para sensibilidad
BUFFERS_TO_TEST = ["3m", "6m", "12m"]
PRINCIPAL_BUFFER = "6m"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def impute_nan(df: pd.DataFrame, continuous: list, binary: list, verbose: bool = False) -> pd.DataFrame:
    df = df.copy()
    for col in continuous:
        n = df[col].isna().sum()
        if n > 0:
            df[col] = df.groupby("license_type")[col].transform(
                lambda x: x.fillna(x.median())
            )
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
            if verbose:
                print(f"      {col}: {n} imputados")
    for col in binary:
        n = df[col].isna().sum()
        if n > 0:
            df[col] = df[col].fillna(0).astype(int)
            if verbose:
                print(f"      {col}: {n} imputados con 0")
    return df


def get_buffer_specific_vars(buffer_name: str):
    """Adapta nombres de variables al buffer (age_at_T_3m vs 6m vs 12m, etc.)"""
    control = [f"age_at_T_{buffer_name}", f"psc_regime_active_{buffer_name}"]
    return control + ATTR_CONTINUOUS + GOVERNANCE_VARS, ATTR_BINARY, control


# ==============================================================================
# MÉTRICAS DE PRIORITIZATION
# ==============================================================================

def compute_prioritization_metrics(y_true, y_proba, label="") -> dict:
    """Calcula métricas reorientadas a risk prioritization."""
    metrics = {}

    # Métricas estándar (reportadas, no primarias)
    metrics["AUC_ROC"] = roc_auc_score(y_true, y_proba)
    metrics["AUC_PR"] = average_precision_score(y_true, y_proba)
    metrics["Brier"] = brier_score_loss(y_true, y_proba)

    # Métricas de prioritization
    df = pd.DataFrame({"y": y_true, "score": y_proba}).sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)
    df["percentile"] = df["rank"] / len(df)

    n_pos = df["y"].sum()
    base_rate = n_pos / len(df) if len(df) > 0 else 0

    # Top-decile capture rate
    top_decile = df.head(int(len(df) * 0.10))
    metrics["TopDecile_CaptureRate"] = top_decile["y"].sum() / n_pos if n_pos > 0 else 0
    metrics["TopDecile_PrecisionAt10pct"] = top_decile["y"].mean()

    # Lift en distintos K
    for k_pct in [0.10, 0.20, 0.30, 0.50]:
        top_k = df.head(int(len(df) * k_pct))
        precision_k = top_k["y"].mean()
        lift_k = precision_k / base_rate if base_rate > 0 else 0
        metrics[f"Lift_at_{int(k_pct*100)}pct"] = lift_k
        metrics[f"Precision_at_{int(k_pct*100)}pct"] = precision_k
        metrics[f"Recall_at_{int(k_pct*100)}pct"] = top_k["y"].sum() / n_pos if n_pos > 0 else 0

    return metrics


def print_metrics(metrics: dict, label: str = ""):
    print(f"\n      {label}:")
    print(f"        AUC ROC                  : {metrics['AUC_ROC']:.4f}")
    print(f"        AUC PR                   : {metrics['AUC_PR']:.4f}")
    print(f"        Brier                    : {metrics['Brier']:.4f}")
    print(f"        TopDecile_CaptureRate    : {metrics['TopDecile_CaptureRate']:.4f}")
    print(f"        TopDecile_PrecisionAt10pct: {metrics['TopDecile_PrecisionAt10pct']:.4f}")
    for k in [10, 20, 30, 50]:
        print(f"        Lift_at_{k}pct          : {metrics[f'Lift_at_{k}pct']:.3f}  "
              f"(prec={metrics[f'Precision_at_{k}pct']:.3f}, "
              f"recall={metrics[f'Recall_at_{k}pct']:.3f})")


def plot_calibration(y_true, y_proba, label, outpath):
    fig, ax = plt.subplots(figsize=(7, 6))
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=10, strategy='quantile')
    ax.plot(prob_pred, prob_true, marker='o', linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfecto')
    ax.set_xlabel("Probabilidad predicha (media por bin)")
    ax.set_ylabel("Fracción real positiva")
    ax.set_title(f"Calibration plot — {label}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120)
    plt.close()


def plot_lift_curve(y_true, y_proba, label, outpath):
    df = pd.DataFrame({"y": y_true, "score": y_proba}).sort_values("score", ascending=False).reset_index(drop=True)
    n = len(df)
    n_pos = df["y"].sum()
    base = n_pos / n
    pcts = np.linspace(0.01, 1.0, 100)
    lifts = []
    for p in pcts:
        top = df.head(max(1, int(n * p)))
        prec = top["y"].mean()
        lifts.append(prec / base if base > 0 else 0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(pcts * 100, lifts, linewidth=2)
    ax.axhline(y=1, color='k', linestyle='--', alpha=0.4, label='Random')
    ax.set_xlabel("Top K% firmas priorizadas")
    ax.set_ylabel("Lift")
    ax.set_title(f"Lift curve — {label}")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120)
    plt.close()


# ==============================================================================
# FIT & EVALUATE
# ==============================================================================

def fit_logit_rf(X_train, X_test, y_train, y_test, continuous, output_prefix, label, all_X_index, df_full):
    """Entrena Logit + RF y devuelve modelos + métricas + predicciones."""
    # Scaler para Logit
    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[continuous] = scaler.fit_transform(X_train[continuous])
    X_test_s[continuous] = scaler.transform(X_test[continuous])

    # Logit
    logit_sk = LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs")
    logit_sk.fit(X_train_s, y_train)
    y_proba_l = logit_sk.predict_proba(X_test_s)[:, 1]

    # statsmodels Logit
    X_train_sm = sm.add_constant(X_train_s)
    try:
        try:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=200, method="newton")
        except Exception:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=500, method="lbfgs")
        pseudo_r2 = logit_sm.prsquared
        coefs_df = pd.DataFrame({
            "variable": logit_sm.params.index,
            "coef": logit_sm.params.values,
            "std_err": logit_sm.bse.values,
            "z": logit_sm.tvalues.values,
            "p_value": logit_sm.pvalues.values,
            "ci_low": logit_sm.conf_int()[0].values,
            "ci_high": logit_sm.conf_int()[1].values,
        })
        coefs_df["odds_ratio"] = np.exp(coefs_df["coef"])
        coefs_df["or_ci_low"] = np.exp(coefs_df["ci_low"])
        coefs_df["or_ci_high"] = np.exp(coefs_df["ci_high"])
        coefs_df["sig"] = coefs_df["p_value"].apply(
            lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        )
        coefs_df.to_csv(DATA / f"{output_prefix}_logit_coefs.csv", index=False)
    except Exception as e:
        print(f"      ⚠ Error statsmodels: {e}")
        pseudo_r2 = np.nan

    # RF
    rf = RandomForestClassifier(n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_proba_r = rf.predict_proba(X_test)[:, 1]

    # Métricas
    metrics_l = compute_prioritization_metrics(y_test, y_proba_l, label=f"{label} Logit")
    metrics_l["Pseudo_R2"] = pseudo_r2
    metrics_r = compute_prioritization_metrics(y_test, y_proba_r, label=f"{label} RF")

    print_metrics(metrics_l, label=f"{label} - Logit")
    print_metrics(metrics_r, label=f"{label} - RF")

    # Importance del RF
    perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    imp_df = pd.DataFrame({
        "feature": X_train.columns,
        "gini_importance": rf.feature_importances_,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)
    imp_df.to_csv(DATA / f"{output_prefix}_rf_importances.csv", index=False)

    # Guardar métricas
    metrics_df = pd.DataFrame([
        {"model": f"{label}_Logit", **metrics_l},
        {"model": f"{label}_RF", **metrics_r},
    ])
    metrics_df.to_csv(DATA / f"{output_prefix}_metrics.csv", index=False)

    # Plots
    plot_calibration(y_test, y_proba_r, f"{label} - RF", DATA / f"{output_prefix}_calibration_rf.png")
    plot_lift_curve(y_test, y_proba_r, f"{label} - RF", DATA / f"{output_prefix}_lift_rf.png")
    plot_calibration(y_test, y_proba_l, f"{label} - Logit", DATA / f"{output_prefix}_calibration_logit.png")
    plot_lift_curve(y_test, y_proba_l, f"{label} - Logit", DATA / f"{output_prefix}_lift_logit.png")

    # Predicciones (con FRN si está disponible)
    preds_df = pd.DataFrame({
        "y_true": y_test,
        "y_proba_logit": y_proba_l,
        "y_proba_rf": y_proba_r,
    })
    if "frn" in df_full.columns:
        preds_df.insert(0, "frn", df_full.loc[X_test.index, "frn"].values)
    preds_df.to_csv(DATA / f"{output_prefix}_predictions.csv", index=False)

    return {
        "logit_sk": logit_sk, "rf": rf, "scaler": scaler,
        "metrics_logit": metrics_l, "metrics_rf": metrics_r,
        "imp_df": imp_df,
    }


# ==============================================================================
# 1. CARGA Y PREPARACIÓN
# ==============================================================================

section("1. CARGA Y PREPARACIÓN")

print(f"\n[1.1] Leyendo dataset principal (buffer {PRINCIPAL_BUFFER})...")
df = pd.read_csv(DATA / f"dataset_final_{PRINCIPAL_BUFFER}.csv", low_memory=False)
print(f"      {len(df):,} firmas")
print(f"      y_event rate: {df[OUTCOME].mean():.1%}")

# Asegurar tipos
df["status_effective_date_dt"] = pd.to_datetime(df["status_effective_date"], errors="coerce")
df["incorporation_dt"] = pd.to_datetime(df["ch_incorporation_date"], errors="coerce")
df["frn"] = df["frn"].astype(str)

# Imputación
continuous_for_imp = [f"age_at_T_{PRINCIPAL_BUFFER}", f"psc_regime_active_{PRINCIPAL_BUFFER}"] + ATTR_CONTINUOUS + GOVERNANCE_VARS
df = impute_nan(df, continuous_for_imp, ATTR_BINARY)

# Dummies
cat_dummies = pd.get_dummies(df[CATEGORICAL_FEATURE], prefix="lag")
base_col = f"lag_{CATEGORICAL_BASE}"
if base_col in cat_dummies.columns:
    cat_dummies = cat_dummies.drop(columns=[base_col])
cat_dummies = cat_dummies.astype(int)
df = pd.concat([df, cat_dummies], axis=1)
dummy_cols = list(cat_dummies.columns)

continuous_vars, binary_vars, control_vars = get_buffer_specific_vars(PRINCIPAL_BUFFER)
feature_cols = continuous_vars + binary_vars + dummy_cols
print(f"\n[1.2] Features ({len(feature_cols)}): {feature_cols}")


# ==============================================================================
# 2. SPLIT ALEATORIO (referencia)
# ==============================================================================

section("2. VALIDACIÓN A: SPLIT ALEATORIO 70/30")

X = df[feature_cols].astype(float)
y = df[OUTCOME].astype(int).values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
print(f"\n  Train: {len(X_tr):,} ({y_tr.sum()} eventos, {y_tr.mean():.1%})")
print(f"  Test : {len(X_te):,} ({y_te.sum()} eventos, {y_te.mean():.1%})")

result_random = fit_logit_rf(X_tr, X_te, y_tr, y_te, continuous_vars,
                                output_prefix="model_v3_random",
                                label="Random Split",
                                all_X_index=X.index,
                                df_full=df)


# ==============================================================================
# 3. SPLIT TEMPORAL ESTRICTO
# ==============================================================================

section("3. VALIDACIÓN B: SPLIT TEMPORAL ESTRICTO")

# Train: y=1 con status < 2020 + y=0 con incorporation < 2018
# Test : y=1 con status >= 2020 + y=0 con incorporation >= 2018
mask_train = pd.Series(False, index=df.index)
mask_train[(df[OUTCOME] == 1) & (df["status_effective_date_dt"] < TEMPORAL_SPLIT_DATE)] = True
mask_train[(df[OUTCOME] == 0) & (df["incorporation_dt"] < ACTIVE_RECENT_INCORPORATION)] = True

mask_test = ~mask_train

df_train = df[mask_train].copy()
df_test = df[mask_test].copy()

print(f"\n  Train: {len(df_train):,}")
print(f"    y=1: {(df_train[OUTCOME] == 1).sum()} (status_eff < {TEMPORAL_SPLIT_DATE.date()})")
print(f"    y=0: {(df_train[OUTCOME] == 0).sum()} (incorp < {ACTIVE_RECENT_INCORPORATION.date()})")
print(f"\n  Test : {len(df_test):,}")
print(f"    y=1: {(df_test[OUTCOME] == 1).sum()} (status_eff >= {TEMPORAL_SPLIT_DATE.date()})")
print(f"    y=0: {(df_test[OUTCOME] == 0).sum()} (incorp >= {ACTIVE_RECENT_INCORPORATION.date()})")

if len(df_train) > 50 and len(df_test) > 30 and df_train[OUTCOME].sum() > 10 and df_test[OUTCOME].sum() > 5:
    X_tr_t = df_train[feature_cols].astype(float)
    y_tr_t = df_train[OUTCOME].astype(int).values
    X_te_t = df_test[feature_cols].astype(float)
    y_te_t = df_test[OUTCOME].astype(int).values

    result_temporal = fit_logit_rf(
        X_tr_t, X_te_t, y_tr_t, y_te_t, continuous_vars,
        output_prefix="model_v3_temporal",
        label="Temporal Split",
        all_X_index=X.index, df_full=df
    )
else:
    print(f"\n  ⚠ Muestra insuficiente para split temporal. Saltando.")
    result_temporal = None


# ==============================================================================
# 4. SHAP SOBRE MODELO TEMPORAL (real)
# ==============================================================================

section("4. SHAP SOBRE MODELO TEMPORAL")

if result_temporal:
    try:
        import shap

        rf_temporal = result_temporal["rf"]
        X_te_t_for_shap = df_test[feature_cols].astype(float)

        print(f"\n  Calculando SHAP sobre test temporal ({len(X_te_t_for_shap)} firmas)...")
        explainer = shap.TreeExplainer(rf_temporal)
        shap_raw = explainer.shap_values(X_te_t_for_shap)
        if isinstance(shap_raw, list):
            shap_values = shap_raw[1]
        elif hasattr(shap_raw, "ndim") and shap_raw.ndim == 3:
            shap_values = shap_raw[:, :, 1]
        else:
            shap_values = shap_raw

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_imp_df = pd.DataFrame({
            "feature": feature_cols,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False)
        shap_imp_df.to_csv(DATA / "shap_v3_importances.csv", index=False)

        print(f"\n  SHAP top 10:")
        print(shap_imp_df.head(10).round(4).to_string(index=False))

        # Reconciliación Logit vs SHAP
        logit_coefs_path = DATA / "model_v3_temporal_logit_coefs.csv"
        if logit_coefs_path.exists():
            logit_df = pd.read_csv(logit_coefs_path)
            logit_df = logit_df[logit_df["variable"] != "const"].copy()
            logit_df["abs_coef"] = logit_df["coef"].abs()
            recon = shap_imp_df.merge(
                logit_df[["variable", "abs_coef", "p_value", "sig"]],
                left_on="feature", right_on="variable", how="left"
            ).drop(columns=["variable"])
            recon["rank_shap"] = recon["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
            recon["rank_logit"] = recon["abs_coef"].rank(ascending=False, method="min").astype(int)
            recon["rank_delta"] = recon["rank_logit"] - recon["rank_shap"]
            recon.to_csv(DATA / "shap_v3_logit_reconciliation.csv", index=False)
            print(f"\n  Reconciliación Logit vs SHAP:")
            print(recon[["feature", "mean_abs_shap", "abs_coef", "p_value", "sig",
                          "rank_shap", "rank_logit", "rank_delta"]]
                  .head(15).round(4).to_string(index=False))

        # SHAP plots
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_te_t_for_shap, feature_names=feature_cols, show=False)
        plt.tight_layout()
        plt.savefig(DATA / "shap_v3_summary_plot.png", dpi=120, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(9, 7))
        shap.summary_plot(shap_values, X_te_t_for_shap, feature_names=feature_cols,
                           plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(DATA / "shap_v3_bar_plot.png", dpi=120, bbox_inches="tight")
        plt.close()

    except ImportError:
        print(f"      ⚠ SHAP no instalado. Instalar con: pip install shap")
        shap_values = None
else:
    print(f"\n  Sin modelo temporal, saltando SHAP.")
    shap_values = None


# ==============================================================================
# 5. ANÁLISIS DE SENSIBILIDAD: BUFFERS 3m Y 12m
# ==============================================================================

section("5. ANÁLISIS DE SENSIBILIDAD (3m y 12m)")

sensitivity_results = {}

for buf in ["3m", "12m"]:
    print(f"\n  --- Buffer {buf} ---")
    df_buf = pd.read_csv(DATA / f"dataset_final_{buf}.csv", low_memory=False)
    df_buf["frn"] = df_buf["frn"].astype(str)

    cont_b, bin_b, ctrl_b = get_buffer_specific_vars(buf)
    cont_for_imp = ctrl_b + ATTR_CONTINUOUS + GOVERNANCE_VARS
    df_buf = impute_nan(df_buf, cont_for_imp, ATTR_BINARY)

    cat_dum_b = pd.get_dummies(df_buf[CATEGORICAL_FEATURE], prefix="lag")
    base = f"lag_{CATEGORICAL_BASE}"
    if base in cat_dum_b.columns:
        cat_dum_b = cat_dum_b.drop(columns=[base])
    cat_dum_b = cat_dum_b.astype(int)
    df_buf = pd.concat([df_buf, cat_dum_b], axis=1)
    dum_cols_b = list(cat_dum_b.columns)
    feature_cols_b = cont_b + bin_b + dum_cols_b

    X_b = df_buf[feature_cols_b].astype(float)
    y_b = df_buf[OUTCOME].astype(int).values
    X_tr_b, X_te_b, y_tr_b, y_te_b = train_test_split(
        X_b, y_b, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_b
    )

    result_b = fit_logit_rf(
        X_tr_b, X_te_b, y_tr_b, y_te_b, cont_b,
        output_prefix=f"model_v3_{buf}_random",
        label=f"Buffer {buf}", all_X_index=X_b.index, df_full=df_buf
    )
    sensitivity_results[buf] = result_b


# ==============================================================================
# 6. TABLA COMPARATIVA FINAL
# ==============================================================================

section("6. TABLA COMPARATIVA")

rows = []
rows.append({
    "model": "Random Split 6m - Logit",
    "AUC_ROC": result_random["metrics_logit"]["AUC_ROC"],
    "AUC_PR": result_random["metrics_logit"]["AUC_PR"],
    "Brier": result_random["metrics_logit"]["Brier"],
    "Pseudo_R2": result_random["metrics_logit"].get("Pseudo_R2", np.nan),
    "TopDecile_Capture": result_random["metrics_logit"]["TopDecile_CaptureRate"],
    "Lift_10pct": result_random["metrics_logit"]["Lift_at_10pct"],
    "Lift_20pct": result_random["metrics_logit"]["Lift_at_20pct"],
})
rows.append({
    "model": "Random Split 6m - RF",
    "AUC_ROC": result_random["metrics_rf"]["AUC_ROC"],
    "AUC_PR": result_random["metrics_rf"]["AUC_PR"],
    "Brier": result_random["metrics_rf"]["Brier"],
    "Pseudo_R2": np.nan,
    "TopDecile_Capture": result_random["metrics_rf"]["TopDecile_CaptureRate"],
    "Lift_10pct": result_random["metrics_rf"]["Lift_at_10pct"],
    "Lift_20pct": result_random["metrics_rf"]["Lift_at_20pct"],
})
if result_temporal:
    rows.append({
        "model": "Temporal Split 6m - Logit",
        "AUC_ROC": result_temporal["metrics_logit"]["AUC_ROC"],
        "AUC_PR": result_temporal["metrics_logit"]["AUC_PR"],
        "Brier": result_temporal["metrics_logit"]["Brier"],
        "Pseudo_R2": result_temporal["metrics_logit"].get("Pseudo_R2", np.nan),
        "TopDecile_Capture": result_temporal["metrics_logit"]["TopDecile_CaptureRate"],
        "Lift_10pct": result_temporal["metrics_logit"]["Lift_at_10pct"],
        "Lift_20pct": result_temporal["metrics_logit"]["Lift_at_20pct"],
    })
    rows.append({
        "model": "Temporal Split 6m - RF",
        "AUC_ROC": result_temporal["metrics_rf"]["AUC_ROC"],
        "AUC_PR": result_temporal["metrics_rf"]["AUC_PR"],
        "Brier": result_temporal["metrics_rf"]["Brier"],
        "Pseudo_R2": np.nan,
        "TopDecile_Capture": result_temporal["metrics_rf"]["TopDecile_CaptureRate"],
        "Lift_10pct": result_temporal["metrics_rf"]["Lift_at_10pct"],
        "Lift_20pct": result_temporal["metrics_rf"]["Lift_at_20pct"],
    })
for buf, res in sensitivity_results.items():
    rows.append({
        "model": f"Random Split {buf} - RF",
        "AUC_ROC": res["metrics_rf"]["AUC_ROC"],
        "AUC_PR": res["metrics_rf"]["AUC_PR"],
        "Brier": res["metrics_rf"]["Brier"],
        "Pseudo_R2": np.nan,
        "TopDecile_Capture": res["metrics_rf"]["TopDecile_CaptureRate"],
        "Lift_10pct": res["metrics_rf"]["Lift_at_10pct"],
        "Lift_20pct": res["metrics_rf"]["Lift_at_20pct"],
    })

comp_df = pd.DataFrame(rows)
comp_df.to_csv(DATA / "model_v3_comparison.csv", index=False)
print(f"\n{comp_df.round(4).to_string(index=False)}")
print(f"\n→ {DATA / 'model_v3_comparison.csv'}")


# ==============================================================================
# 7. RISK PRIORITIZATION SCORE — FIRMAS ACTIVE
# ==============================================================================

section("7. RISK PRIORITIZATION SCORE PARA FIRMAS ACTIVE")

# Tomar todas las firmas con y_event=0 (active) y aplicar el modelo
active_mask = df[OUTCOME] == 0
df_active = df[active_mask].copy()
print(f"\n  Firmas active: {len(df_active):,}")

X_active = df_active[feature_cols].astype(float)

# Usar el modelo del split TEMPORAL (más conservador) si disponible, sino el random
chosen_model_rf = result_temporal["rf"] if result_temporal else result_random["rf"]
chosen_model_scaler = result_temporal["scaler"] if result_temporal else result_random["scaler"]
chosen_logit = result_temporal["logit_sk"] if result_temporal else result_random["logit_sk"]
chosen_label = "temporal" if result_temporal else "random"
print(f"  Modelo usado: {chosen_label}")

# Predicciones
scores_rf = chosen_model_rf.predict_proba(X_active)[:, 1]
X_active_s = X_active.copy()
X_active_s[continuous_vars] = chosen_model_scaler.transform(X_active[continuous_vars])
scores_logit = chosen_logit.predict_proba(X_active_s)[:, 1]

# Score híbrido (promedio)
df_active["score_logit"] = scores_logit
df_active["score_rf"] = scores_rf
df_active["score_hybrid"] = (scores_logit + scores_rf) / 2
df_active["rank"] = df_active["score_hybrid"].rank(ascending=False, method="min").astype(int)

# Razones SHAP por firma (top 3 positive contributors)
if result_temporal and shap_values is not None:
    print(f"\n  Calculando razones SHAP por firma active...")
    try:
        explainer_active = shap.TreeExplainer(chosen_model_rf)
        shap_active_raw = explainer_active.shap_values(X_active)
        if isinstance(shap_active_raw, list):
            shap_active = shap_active_raw[1]
        elif hasattr(shap_active_raw, "ndim") and shap_active_raw.ndim == 3:
            shap_active = shap_active_raw[:, :, 1]
        else:
            shap_active = shap_active_raw

        # Para cada firma, top 3 features que más empujan el score arriba
        top3_features = []
        top3_values = []
        for i in range(len(df_active)):
            row_shap = shap_active[i]
            top_idx = np.argsort(-row_shap)[:3]  # más positivos
            top3_features.append("; ".join([feature_cols[j] for j in top_idx]))
            top3_values.append("; ".join([f"{row_shap[j]:+.3f}" for j in top_idx]))
        df_active["top3_reasons_features"] = top3_features
        df_active["top3_reasons_shap"] = top3_values
    except Exception as e:
        print(f"    ⚠ Error SHAP per-firm: {e}")

# Salida con columnas relevantes
out_cols = [
    "frn", "firm_name", "license_type", "is_emi", "is_small",
    "ch_company_number", "ch_company_status", "ch_incorporation_date",
    "score_logit", "score_rf", "score_hybrid", "rank",
] + ([c for c in ["top3_reasons_features", "top3_reasons_shap"] if c in df_active.columns])

# Filtrar columnas que existen
out_cols = [c for c in out_cols if c in df_active.columns]

priority_list = df_active.sort_values("rank")[out_cols].copy()
priority_list.to_csv(DATA / "risk_priority_list.csv", index=False)
print(f"\n  → {DATA / 'risk_priority_list.csv'}  ({len(priority_list):,} firmas)")

print(f"\n  TOP 20 firmas active priorizadas:")
top20 = priority_list.head(20)[["frn", "firm_name", "license_type", "score_hybrid", "rank"]]
print(top20.to_string(index=False))


# ==============================================================================
# 8. RESUMEN
# ==============================================================================

section("RESUMEN")

print(f"""
Outputs principales:
  ✓ model_v3_random_* (split aleatorio 70/30, buffer 6m)
  ✓ model_v3_temporal_* (split temporal estricto, buffer 6m)
  ✓ model_v3_3m_random_*, model_v3_12m_random_* (sensibilidad)
  ✓ shap_v3_* (SHAP del modelo temporal)
  ✓ model_v3_comparison.csv (tabla comparativa final)
  ✓ risk_priority_list.csv ({len(priority_list)} firmas active rankeadas)

Variables NO incluidas (decisiones documentadas):
  - regulatory_categories_count y derivadas (borradas por FCA al cancelar)
  - years_authorized_atT (construcción tautológica)
  - Bloque financiero iXBRL (cobertura asimétrica 17% y=1 vs 66% y=0)

CIERRE de compromisos Hito 3:
  ✓ Variables financieras iXBRL exploradas (documentar limitación)
  ✓ PCA governance reconstruido (size + concentration)
  ✓ SHAP reconciliación Logit vs RF
  ✓ Reframe a risk prioritization + validación temporal

Próximo paso: redacción del informe TFM.
""")
