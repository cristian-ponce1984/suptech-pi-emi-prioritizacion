"""
build_model_final.py
=====================
Modelo FINAL (versión limpia, sin flag_no_filings) + SHAP.

Versión depurada del modelo completo (build_model_full.py) tras detectar:
  - flag_no_filings causaba separación cuasi-perfecta (OR=0.0009, IC degenerado).
    Las 9 firmas con flag=1 son branches BR* con y_event=0; el coeficiente
    explosivo no era metodológicamente sostenible aunque inflara levemente
    el AUC. Solución: eliminar la dummy específica. Las 9 firmas se quedan
    en la muestra (siguen siendo entidades válidas), simplemente sin marca.

ESTRUCTURA
----------
Modelo PRINCIPAL (limpio, A+B + Grupo C con PCA):
  - 13 features (sin flag_no_filings)
  - Outputs: data/model_final_*

Modelo ROBUSTEZ (A+B + Grupo C crudas):
  - Mismo conjunto que model_full original, sin cambios
  - Outputs: data/model_robust_* (sobrescribe los anteriores)

SHAP sobre RF del modelo principal:
  - Summary plot (variables ordenadas por |SHAP|)
  - Bar plot (importancia agregada)
  - Dependence plots de las top 4 variables
  - Tabla comparativa: |coef_logit| vs mean |SHAP_rf| para cada variable
  - Outputs: data/shap_*

USO
---
    python build_model_final.py

DEPENDENCIAS
------------
    pandas numpy scikit-learn matplotlib statsmodels shap
    Si shap no está: pip install shap
"""

from __future__ import annotations

from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

INPUT = Path("data/dataset_step3_modeling.csv")
OUTDIR = Path("data")
OUTDIR.mkdir(exist_ok=True)

OUTCOME = "y_event"
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

# --- ESPECIFICACIÓN PRINCIPAL (PCA) ---
PRINCIPAL_CONTINUOUS = [
    # A+B
    "years_authorized",
    "regulatory_categories_count",
    # C — PCA + compliance
    "governance_size_index",
    "governance_concentration_index",
    "log_late_filings_count",
    "late_filings_rate",
    "accounts_filings_count",
]
PRINCIPAL_BINARY = [
    "is_small",
    # flag_no_filings ELIMINADO: causaba separación cuasi-perfecta con OR=0.0009
    # y IC degenerado. Solo 9 firmas branches (BR*) tenían flag=1, todas con
    # y_event=0, generando un coeficiente metodológicamente insostenible.
    # Las 9 firmas siguen en la muestra pero sin la dummy específica.
]

# --- ESPECIFICACIÓN DE ROBUSTEZ (variables crudas Grupo C) ---
ROBUST_CONTINUOUS = [
    # A+B (idénticas)
    "years_authorized",
    "regulatory_categories_count",
    # C — crudas (sin PCA)
    "director_count",
    "director_total_historic",
    "total_officers",
    "secretary_count",
    "log_director_changes_3y",
    "nationality_diversity",
    "psc_count",
    "psc_top3_control_pct",
    "log_late_filings_count",
    "late_filings_rate",
    "accounts_filings_count",
]
ROBUST_BINARY = [
    "is_small",
    "flag_no_filings",
]

CATEGORICAL_FEATURE = "incorporation_to_authorization_lag_bucket"
CATEGORICAL_BASE = "mature_entry"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# FUNCIONES AUXILIARES
# ==============================================================================

def impute_nan(df: pd.DataFrame, continuous: list, binary: list, verbose: bool = True) -> pd.DataFrame:
    """Imputa NaN: continuas por mediana de license_type; binarias por 0."""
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
                print(f"      {col}: {n} imputados (mediana por license_type)")
    for col in binary:
        n = df[col].isna().sum()
        if n > 0:
            df[col] = df[col].fillna(0).astype(int)
            if verbose:
                print(f"      {col}: {n} imputados con 0")
    return df


def build_feature_matrix(df: pd.DataFrame, continuous: list, binary: list,
                         cat_dummies: pd.DataFrame) -> pd.DataFrame:
    """Construye X concatenando continuas, binarias y dummies."""
    X = pd.concat([
        df[continuous + binary].astype(float),
        cat_dummies.astype(float),
    ], axis=1)
    return X


def diagnose_vif(X: pd.DataFrame, label: str) -> pd.DataFrame:
    """Imprime VIFs y devuelve DataFrame con los valores."""
    print(f"\n      VIF ({label}):")
    X_for_vif = X.copy()
    X_for_vif["_const"] = 1.0
    vif_data = []
    for i, col in enumerate(X.columns):
        try:
            v = variance_inflation_factor(X_for_vif.values, i)
            vif_data.append({"feature": col, "VIF": v})
        except Exception:
            vif_data.append({"feature": col, "VIF": np.nan})
    vif_df = pd.DataFrame(vif_data).sort_values("VIF", ascending=False)
    print(vif_df.to_string(index=False))
    rank = np.linalg.matrix_rank(X.values)
    print(f"      Rank: {rank} de {X.shape[1]} columnas")
    return vif_df


def fit_and_evaluate(X: pd.DataFrame, y: np.ndarray, continuous: list,
                     model_label: str, output_prefix: str) -> dict:
    """
    Estima Logit (sklearn + statsmodels) y RF.
    Calcula métricas en test y CV.
    Guarda CSVs y gráficos con prefix.
    Devuelve dict con métricas para la tabla comparativa.
    """
    # --- Train/test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n      Train: {len(X_train):,} ({y_train.sum()} eventos)")
    print(f"      Test : {len(X_test):,} ({y_test.sum()} eventos)")

    # --- Estandarización (solo continuas) ---
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[continuous] = scaler.fit_transform(X_train[continuous])
    X_test_scaled[continuous] = scaler.transform(X_test[continuous])

    # --- LOGIT (sklearn para predicción, statsmodels para inferencia) ---
    print(f"\n      Estimando Logit ({model_label})...")
    logit_sk = LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs")
    logit_sk.fit(X_train_scaled, y_train)
    y_proba_logit = logit_sk.predict_proba(X_test_scaled)[:, 1]
    y_pred_logit = logit_sk.predict(X_test_scaled)

    metrics_logit = {
        "AUC_ROC": roc_auc_score(y_test, y_proba_logit),
        "AUC_PR": average_precision_score(y_test, y_proba_logit),
        "Brier": brier_score_loss(y_test, y_proba_logit),
        "Accuracy": accuracy_score(y_test, y_pred_logit),
        "Precision": precision_score(y_test, y_pred_logit),
        "Recall": recall_score(y_test, y_pred_logit),
        "F1": f1_score(y_test, y_pred_logit),
    }

    # CV
    logit_cv_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("logit", LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_scores_logit = cross_val_score(logit_cv_pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    metrics_logit["AUC_CV_mean"] = cv_scores_logit.mean()
    metrics_logit["AUC_CV_std"] = cv_scores_logit.std()

    print(f"\n      Métricas Logit:")
    for k, v in metrics_logit.items():
        print(f"        {k:12s}: {v:.4f}")

    # Inferencia con statsmodels
    print(f"\n      Estimando Logit con statsmodels...")
    X_train_sm = sm.add_constant(X_train_scaled)
    try:
        try:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=200, method="newton")
            method_used = "newton"
        except Exception:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=500, method="lbfgs")
            method_used = "lbfgs"
        print(f"      Convergió con: {method_used}")
        print(f"      Pseudo R² (McFadden): {logit_sm.prsquared:.4f}")
        print(f"      Log-likelihood: {logit_sm.llf:.2f}")
        print(f"      LLR p-value   : {logit_sm.llr_pvalue:.4e}")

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
        coefs_df.to_csv(OUTDIR / f"{output_prefix}_logit_coefs.csv", index=False)
        print(f"\n      Coeficientes (top por |coef|):")
        print(coefs_df[["variable", "coef", "p_value", "odds_ratio",
                        "or_ci_low", "or_ci_high", "sig"]]
              .sort_values("p_value").head(15).round(4).to_string(index=False))
        print(f"\n      → {OUTDIR / (output_prefix + '_logit_coefs.csv')}")
        metrics_logit["Pseudo_R2"] = logit_sm.prsquared
    except Exception as e:
        print(f"      ⚠ Error en statsmodels: {e}")
        metrics_logit["Pseudo_R2"] = np.nan

    # --- RANDOM FOREST ---
    print(f"\n      Estimando RF...")
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]
    y_pred_rf = rf.predict(X_test)

    metrics_rf = {
        "AUC_ROC": roc_auc_score(y_test, y_proba_rf),
        "AUC_PR": average_precision_score(y_test, y_proba_rf),
        "Brier": brier_score_loss(y_test, y_proba_rf),
        "Accuracy": accuracy_score(y_test, y_pred_rf),
        "Precision": precision_score(y_test, y_pred_rf),
        "Recall": recall_score(y_test, y_pred_rf),
        "F1": f1_score(y_test, y_pred_rf),
    }
    cv_scores_rf = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    metrics_rf["AUC_CV_mean"] = cv_scores_rf.mean()
    metrics_rf["AUC_CV_std"] = cv_scores_rf.std()

    print(f"\n      Métricas RF:")
    for k, v in metrics_rf.items():
        print(f"        {k:12s}: {v:.4f}")

    # Importancias RF
    print(f"\n      Permutation importance (n_repeats=10)...")
    perm = permutation_importance(rf, X_test, y_test, n_repeats=10,
                                   random_state=RANDOM_STATE, n_jobs=-1)
    importances_df = pd.DataFrame({
        "feature": X.columns,
        "gini_importance": rf.feature_importances_,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    }).sort_values("permutation_importance_mean", ascending=False)
    importances_df.to_csv(OUTDIR / f"{output_prefix}_rf_importances.csv", index=False)
    print(f"      Top 10 por permutation importance:")
    print(importances_df.head(10).round(4).to_string(index=False))
    print(f"\n      → {OUTDIR / (output_prefix + '_rf_importances.csv')}")

    # --- METRICS comparativa ---
    metrics_table = pd.DataFrame([
        {"model": f"{model_label}_Logit", **metrics_logit},
        {"model": f"{model_label}_RF", **metrics_rf},
    ])
    metrics_table.to_csv(OUTDIR / f"{output_prefix}_metrics.csv", index=False)
    print(f"      → {OUTDIR / (output_prefix + '_metrics.csv')}")

    # --- PREDICCIONES test set ---
    predictions_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred_logit": y_pred_logit,
        "y_proba_logit": y_proba_logit,
        "y_pred_rf": y_pred_rf,
        "y_proba_rf": y_proba_rf,
    })
    if "frn" in df.columns:
        predictions_df.insert(0, "frn", df.loc[X_test.index, "frn"].values)
    predictions_df.to_csv(OUTDIR / f"{output_prefix}_predictions.csv", index=False)
    print(f"      → {OUTDIR / (output_prefix + '_predictions.csv')}")

    # --- GRÁFICOS ---
    print(f"\n      Generando gráficos...")
    # ROC
    fig, ax = plt.subplots(figsize=(7, 6))
    fpr_l, tpr_l, _ = roc_curve(y_test, y_proba_logit)
    fpr_r, tpr_r, _ = roc_curve(y_test, y_proba_rf)
    ax.plot(fpr_l, tpr_l, label=f"Logit (AUC = {metrics_logit['AUC_ROC']:.3f})", linewidth=2)
    ax.plot(fpr_r, tpr_r, label=f"RF (AUC = {metrics_rf['AUC_ROC']:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_label}")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_roc_curve.png", dpi=120); plt.close()

    # PR
    fig, ax = plt.subplots(figsize=(7, 6))
    pr_l, rc_l, _ = precision_recall_curve(y_test, y_proba_logit)
    pr_r, rc_r, _ = precision_recall_curve(y_test, y_proba_rf)
    ax.plot(rc_l, pr_l, label=f"Logit (AP = {metrics_logit['AUC_PR']:.3f})", linewidth=2)
    ax.plot(rc_r, pr_r, label=f"RF (AP = {metrics_rf['AUC_PR']:.3f})", linewidth=2)
    ax.axhline(y=y.mean(), color="k", linestyle="--", alpha=0.4)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall — {model_label}")
    ax.legend(loc="lower left"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_pr_curve.png", dpi=120); plt.close()

    # Confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name, y_pred in [(axes[0], "Logit", y_pred_logit), (axes[1], "RF", y_pred_rf)]:
        cm = confusion_matrix(y_test, y_pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["No event", "Event"]); ax.set_yticklabels(["No event", "Event"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{name} — {model_label}")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_confusion_matrix.png", dpi=120); plt.close()

    # Importancias plot
    fig, ax = plt.subplots(figsize=(10, max(6, len(X.columns) * 0.3)))
    sorted_imp = importances_df.sort_values("permutation_importance_mean", ascending=True)
    ax.barh(sorted_imp["feature"], sorted_imp["permutation_importance_mean"],
            xerr=sorted_imp["permutation_importance_std"], color="darkorange")
    ax.axvline(x=0, color="k", linestyle="--", alpha=0.3)
    ax.set_xlabel("Permutation Importance"); ax.set_title(f"RF Feature Importance — {model_label}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_feature_importance.png", dpi=120); plt.close()

    print(f"      Gráficos guardados con prefix '{output_prefix}_'")

    return {
        "model_label": model_label,
        "n_features": X.shape[1],
        "Logit_AUC_test": metrics_logit["AUC_ROC"],
        "Logit_AUC_CV": metrics_logit["AUC_CV_mean"],
        "Logit_Brier": metrics_logit["Brier"],
        "Logit_Pseudo_R2": metrics_logit.get("Pseudo_R2", np.nan),
        "RF_AUC_test": metrics_rf["AUC_ROC"],
        "RF_AUC_CV": metrics_rf["AUC_CV_mean"],
        "RF_Brier": metrics_rf["Brier"],
    }


# ==============================================================================
# 1. CARGA Y PREPARACIÓN
# ==============================================================================

section("1. CARGA DE DATOS")

print(f"\n[1.1] Leyendo {INPUT}...")
df = pd.read_csv(INPUT, low_memory=False)
print(f"      {len(df):,} filas × {len(df.columns)} columnas")

# Verificar columnas necesarias
all_features = (set(PRINCIPAL_CONTINUOUS) | set(PRINCIPAL_BINARY)
                | set(ROBUST_CONTINUOUS) | set(ROBUST_BINARY))
missing = [c for c in all_features if c not in df.columns]
if missing:
    raise ValueError(f"Columnas faltantes: {missing}")

print(f"\n[1.2] y_event: {df[OUTCOME].sum():,} positivos ({df[OUTCOME].mean():.1%})")

# Dummies categóricas (mismas para ambos modelos)
print(f"\n[1.3] Generando dummies de {CATEGORICAL_FEATURE} (base = {CATEGORICAL_BASE})")
cat_dummies = pd.get_dummies(df[CATEGORICAL_FEATURE], prefix="lag")
base_col = f"lag_{CATEGORICAL_BASE}"
if base_col in cat_dummies.columns:
    cat_dummies = cat_dummies.drop(columns=[base_col])
cat_dummies = cat_dummies.astype(int)
print(f"      Dummies: {list(cat_dummies.columns)}")


# ==============================================================================
# 2. MODELO PRINCIPAL (con índices PCA)
# ==============================================================================

section("2. MODELO PRINCIPAL — Grupo A+B + Grupo C con índices PCA")

print(f"\n[2.1] Imputación NaN (modelo principal):")
df_p = impute_nan(df, PRINCIPAL_CONTINUOUS, PRINCIPAL_BINARY)

print(f"\n[2.2] Construyendo feature matrix (principal)...")
X_principal = build_feature_matrix(df_p, PRINCIPAL_CONTINUOUS, PRINCIPAL_BINARY, cat_dummies)
y = df_p[OUTCOME].astype(int).values
print(f"      Dimensión: {X_principal.shape}")

print(f"\n[2.3] Diagnóstico VIF (principal):")
diagnose_vif(X_principal, "Principal")

print(f"\n[2.4] Entrenando modelos...")
result_principal = fit_and_evaluate(
    X_principal, y, PRINCIPAL_CONTINUOUS,
    model_label="final", output_prefix="model_final"
)


# ==============================================================================
# 3. MODELO DE ROBUSTEZ (con variables crudas)
# ==============================================================================

section("3. MODELO DE ROBUSTEZ — Grupo A+B + Grupo C con variables CRUDAS")

print(f"\n[3.1] Imputación NaN (modelo robustez):")
df_r = impute_nan(df, ROBUST_CONTINUOUS, ROBUST_BINARY)

print(f"\n[3.2] Construyendo feature matrix (robustez)...")
X_robust = build_feature_matrix(df_r, ROBUST_CONTINUOUS, ROBUST_BINARY, cat_dummies)
print(f"      Dimensión: {X_robust.shape}")

print(f"\n[3.3] Diagnóstico VIF (robustez):")
diagnose_vif(X_robust, "Robustez")

print(f"\n[3.4] Entrenando modelos...")
result_robust = fit_and_evaluate(
    X_robust, y, ROBUST_CONTINUOUS,
    model_label="robust", output_prefix="model_robust"
)


# ==============================================================================
# 4. TABLA COMPARATIVA
# ==============================================================================

section("4. TABLA COMPARATIVA — baseline_clean | full | final | robust")

# Lee métricas previas si existen para tabla comparativa
def load_metrics(path: Path, label: str):
    if not path.exists():
        return None
    try:
        d = pd.read_csv(path)
        # Acepta tanto formato baseline (Logit/RandomForest) como model_full (full_Logit/full_RF)
        if "Logit" in d["model"].values:
            l = d[d["model"] == "Logit"].iloc[0]
            r = d[d["model"] == "RandomForest"].iloc[0]
        else:
            # Formato model_full_metrics.csv tiene full_Logit, full_RF
            l_row = d[d["model"].str.endswith("_Logit")].iloc[0]
            r_row = d[d["model"].str.endswith("_RF")].iloc[0]
            l, r = l_row, r_row
        return {
            "model_label": label,
            "n_features": np.nan,
            "Logit_AUC_test": l["AUC_ROC"],
            "Logit_AUC_CV": l.get("AUC_CV_mean", np.nan),
            "Logit_Brier": l["Brier"],
            "Logit_Pseudo_R2": l.get("Pseudo_R2", np.nan),
            "RF_AUC_test": r["AUC_ROC"],
            "RF_AUC_CV": r.get("AUC_CV_mean", np.nan),
            "RF_Brier": r["Brier"],
        }
    except Exception as e:
        print(f"⚠ Error leyendo {path}: {e}")
        return None

baseline_row = load_metrics(OUTDIR / "baseline_clean_metrics.csv", "baseline_clean (A+B)")
full_row = load_metrics(OUTDIR / "model_full_metrics.csv", "model_full (con flag_no_filings)")

rows = [r for r in [baseline_row, full_row, result_principal, result_robust] if r is not None]
comparison_df = pd.DataFrame(rows)

cols_order = ["model_label", "n_features",
              "Logit_AUC_test", "Logit_AUC_CV", "Logit_Pseudo_R2", "Logit_Brier",
              "RF_AUC_test", "RF_AUC_CV", "RF_Brier"]
comparison_df = comparison_df[cols_order]
comparison_df.to_csv(OUTDIR / "model_comparison.csv", index=False)

print("\n" + comparison_df.round(4).to_string(index=False))
print(f"\n→ {OUTDIR / 'model_comparison.csv'}")


section("5. SHAP — RECONCILIACIÓN LOGIT vs RF")

# Re-construir el RF y X_train del modelo PRINCIPAL para SHAP
# (necesitamos el modelo y la matriz, que se calcularon dentro de fit_and_evaluate)
print(f"\n[5.1] Re-entrenando RF principal para SHAP...")
X_p_train, X_p_test, y_p_train, y_p_test = train_test_split(
    X_principal, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
rf_shap = RandomForestClassifier(
    n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
)
rf_shap.fit(X_p_train, y_p_train)

try:
    import shap

    print(f"\n[5.2] Calculando SHAP values sobre test set ({len(X_p_test)} firmas)...")
    explainer = shap.TreeExplainer(rf_shap)
    # SHAP values del clase positiva (y=1)
    shap_raw = explainer.shap_values(X_p_test)
    # Formato puede ser lista [shap_class0, shap_class1] o array 3D
    if isinstance(shap_raw, list):
        shap_values = shap_raw[1]
    elif hasattr(shap_raw, "ndim") and shap_raw.ndim == 3:
        shap_values = shap_raw[:, :, 1]
    else:
        shap_values = shap_raw

    # Mean |SHAP| por feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp_df = pd.DataFrame({
        "feature": X_principal.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    print(f"\n[5.3] Importancia SHAP (mean |SHAP value| por feature):")
    print(shap_imp_df.round(4).to_string(index=False))
    shap_imp_df.to_csv(OUTDIR / "shap_importances.csv", index=False)
    print(f"\n      → {OUTDIR / 'shap_importances.csv'}")

    # --- Tabla reconciliación Logit vs RF/SHAP ---
    print(f"\n[5.4] Tabla de reconciliación |coef_logit| vs mean|SHAP|...")
    logit_coefs_path = OUTDIR / "model_final_logit_coefs.csv"
    if logit_coefs_path.exists():
        logit_df = pd.read_csv(logit_coefs_path)
        # Tomar |coef| (estandarizado) excluyendo const
        logit_df = logit_df[logit_df["variable"] != "const"].copy()
        logit_df["abs_coef"] = logit_df["coef"].abs()
        # Merge con SHAP
        recon = shap_imp_df.merge(
            logit_df[["variable", "abs_coef", "p_value", "sig"]],
            left_on="feature", right_on="variable", how="left"
        ).drop(columns=["variable"])
        # Rankings
        recon["rank_shap"] = recon["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
        recon["rank_logit"] = recon["abs_coef"].rank(ascending=False, method="min").astype(int)
        recon["rank_delta"] = recon["rank_logit"] - recon["rank_shap"]

        recon_sorted = recon.sort_values("mean_abs_shap", ascending=False)
        print(recon_sorted[["feature", "mean_abs_shap", "abs_coef", "p_value",
                            "sig", "rank_shap", "rank_logit", "rank_delta"]]
              .round(4).to_string(index=False))
        recon.to_csv(OUTDIR / "shap_logit_reconciliation.csv", index=False)
        print(f"\n      → {OUTDIR / 'shap_logit_reconciliation.csv'}")

        # Diagnóstico de divergencias significativas
        print(f"\n[5.5] Diagnóstico de divergencias |rank_logit - rank_shap| > 2:")
        big_diff = recon[recon["rank_delta"].abs() > 2].sort_values("rank_delta")
        if len(big_diff) > 0:
            for _, r in big_diff.iterrows():
                direction = "MÁS importante en Logit" if r["rank_delta"] < 0 else "MÁS importante en RF/SHAP"
                print(f"  {r['feature']:32s}: rank_Logit={r['rank_logit']:>2} "
                      f"vs rank_SHAP={r['rank_shap']:>2}  → {direction}")
        else:
            print("  (ninguna divergencia mayor)")

    # --- Gráficos SHAP ---
    print(f"\n[5.6] Generando gráficos SHAP...")
    # Summary plot (beeswarm)
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_p_test, feature_names=list(X_principal.columns),
                       show=False, max_display=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "shap_summary_plot.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"      → {OUTDIR / 'shap_summary_plot.png'}")

    # Bar plot (importance ranking)
    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_p_test, feature_names=list(X_principal.columns),
                       plot_type="bar", show=False, max_display=14)
    plt.tight_layout()
    plt.savefig(OUTDIR / "shap_bar_plot.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"      → {OUTDIR / 'shap_bar_plot.png'}")

    # Dependence plots de las top 4 variables
    top4 = shap_imp_df.head(4)["feature"].tolist()
    print(f"\n      Dependence plots para top 4: {top4}")
    for feat in top4:
        try:
            plt.figure(figsize=(7, 5))
            feat_idx = list(X_principal.columns).index(feat)
            shap.dependence_plot(feat_idx, shap_values, X_p_test,
                                  feature_names=list(X_principal.columns),
                                  show=False)
            plt.tight_layout()
            outname = f"shap_dependence_{feat}.png"
            plt.savefig(OUTDIR / outname, dpi=120, bbox_inches="tight")
            plt.close()
            print(f"      → {OUTDIR / outname}")
        except Exception as e:
            print(f"      ⚠ Error en dependence plot de {feat}: {e}")

except ImportError:
    print(f"\n      ⚠ Librería 'shap' no instalada. Instalar con:")
    print(f"         pip install shap")
    print(f"      Saltando módulo SHAP...")
except Exception as e:
    print(f"\n      ⚠ Error en módulo SHAP: {e}")
    import traceback
    traceback.print_exc()


# ==============================================================================
# 6. RESUMEN FINAL
# ==============================================================================

section("RESUMEN")

n_baseline_logit_auc = baseline_row["Logit_AUC_test"] if baseline_row else None
delta_p = (result_principal["Logit_AUC_test"] - n_baseline_logit_auc
           if n_baseline_logit_auc else None)
delta_r = (result_robust["Logit_AUC_test"] - n_baseline_logit_auc
           if n_baseline_logit_auc else None)

print(f"""
Outcome           : {OUTCOME}
Muestra           : {len(df):,} firmas matched
Tasa evento       : {df[OUTCOME].mean():.1%}

MODELO PRINCIPAL  (A+B + Grupo C con PCA, {result_principal['n_features']} features):
  Logit AUC test  : {result_principal['Logit_AUC_test']:.4f}
  Logit AUC CV    : {result_principal['Logit_AUC_CV']:.4f}
  Logit Pseudo R² : {result_principal.get('Logit_Pseudo_R2', np.nan):.4f}
  RF    AUC test  : {result_principal['RF_AUC_test']:.4f}
  RF    AUC CV    : {result_principal['RF_AUC_CV']:.4f}

MODELO ROBUSTEZ   (A+B + Grupo C crudas, {result_robust['n_features']} features):
  Logit AUC test  : {result_robust['Logit_AUC_test']:.4f}
  Logit AUC CV    : {result_robust['Logit_AUC_CV']:.4f}
  Logit Pseudo R² : {result_robust.get('Logit_Pseudo_R2', np.nan):.4f}
  RF    AUC test  : {result_robust['RF_AUC_test']:.4f}
  RF    AUC CV    : {result_robust['RF_AUC_CV']:.4f}
""")

if delta_p is not None:
    print(f"Aporte del Grupo C (vs baseline_clean A+B):")
    print(f"  Principal: ΔAUC_test = {delta_p:+.4f}")
    print(f"  Robustez : ΔAUC_test = {delta_r:+.4f}")
    if abs(result_principal['Logit_AUC_test'] - result_robust['Logit_AUC_test']) < 0.01:
        print(f"\n  → Ambas especificaciones (PCA y crudas) dan AUC casi idéntico.")
        print(f"    Conclusión: el resultado es robusto al método de tratamiento del Grupo C.")
    else:
        print(f"\n  → Diferencia AUC entre PCA y crudas: "
              f"{abs(result_principal['Logit_AUC_test'] - result_robust['Logit_AUC_test']):.4f}")

print(f"\nPróximo paso: SHAP sobre RF del modelo principal para reconciliar")
print(f"divergencias Logit-vs-RF (compromiso #2 del feedback Hito 3).")
print(f"Después: iXBRL parsing para variables financieras (compromiso #1).\n")
