"""
build_model_v2.py
==================
Modelo FINAL v2 con bloque financiero iXBRL.

DISEÑO
------
Heredado de build_model_final.py + 3 variables financieras nuevas (Opción C):
  - total_assets_log
  - equity_log
  - financial_data_missing (flag)

Dos especificaciones (replicando la estructura del modelo anterior):
  - PRINCIPAL: A+B + Grupo C con PCA + Financiero
  - ROBUST   : A+B + Grupo C con variables crudas + Financiero

SHAP sobre el RF del modelo principal v2 para reconciliar divergencias.

OUTPUTS
-------
data/model_v2_*           - modelo principal v2 (con financieras)
data/model_robust_v2_*    - modelo robustez v2 (con financieras)
data/shap_v2_*            - SHAP del modelo principal v2
data/model_comparison_v2.csv  - tabla: baseline | model_final | model_v2 | robust_v2

USO
---
    python build_model_v2.py

DEPENDENCIAS
------------
    pandas numpy scikit-learn matplotlib statsmodels shap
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

INPUT = Path("data/dataset_step4_modeling.csv")
OUTDIR = Path("data")
OUTDIR.mkdir(exist_ok=True)

OUTCOME = "y_event"
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

# Heredados del modelo principal (sin flag_no_filings)
AB_CONTINUOUS = [
    "years_authorized",
    "regulatory_categories_count",
]
AB_BINARY = ["is_small"]

# Grupo C — PCA
GROUPC_PCA_CONTINUOUS = [
    "governance_size_index",
    "governance_concentration_index",
    "log_late_filings_count",
    "late_filings_rate",
    "accounts_filings_count",
]

# Grupo C — variables crudas (para modelo robustez)
GROUPC_RAW_CONTINUOUS = [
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

# NUEVO: Financiero (Opción C — 3 variables)
FIN_CONTINUOUS = [
    "total_assets_log",
    "equity_log",
]
FIN_BINARY = [
    "financial_data_missing",
]

# Especificación PRINCIPAL v2
PRINCIPAL_CONTINUOUS = AB_CONTINUOUS + GROUPC_PCA_CONTINUOUS + FIN_CONTINUOUS
PRINCIPAL_BINARY = AB_BINARY + FIN_BINARY

# Especificación ROBUST v2
ROBUST_CONTINUOUS = AB_CONTINUOUS + GROUPC_RAW_CONTINUOUS + FIN_CONTINUOUS
ROBUST_BINARY = AB_BINARY + FIN_BINARY

CATEGORICAL_FEATURE = "incorporation_to_authorization_lag_bucket"
CATEGORICAL_BASE = "mature_entry"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# FUNCIONES AUXILIARES (reutilizadas del modelo final)
# ==============================================================================

def impute_nan(df: pd.DataFrame, continuous: list, binary: list, verbose: bool = True) -> pd.DataFrame:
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


def build_feature_matrix(df, continuous, binary, cat_dummies):
    return pd.concat([
        df[continuous + binary].astype(float),
        cat_dummies.astype(float),
    ], axis=1)


def diagnose_vif(X: pd.DataFrame, label: str) -> pd.DataFrame:
    print(f"\n      VIF ({label}):")
    X_for_vif = X.copy()
    X_for_vif["_const"] = 1.0
    rows = []
    for i, col in enumerate(X.columns):
        try:
            v = variance_inflation_factor(X_for_vif.values, i)
            rows.append({"feature": col, "VIF": v})
        except Exception:
            rows.append({"feature": col, "VIF": np.nan})
    vif_df = pd.DataFrame(rows).sort_values("VIF", ascending=False)
    print(vif_df.to_string(index=False))
    rank = np.linalg.matrix_rank(X.values)
    print(f"      Rank: {rank} de {X.shape[1]} columnas")
    return vif_df


def fit_and_evaluate(X, y, continuous, model_label, output_prefix, df_for_frn):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n      Train: {len(X_train):,} ({y_train.sum()} eventos)")
    print(f"      Test : {len(X_test):,} ({y_test.sum()} eventos)")

    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[continuous] = scaler.fit_transform(X_train[continuous])
    X_test_s[continuous] = scaler.transform(X_test[continuous])

    # Logit
    print(f"\n      Estimando Logit ({model_label})...")
    logit_sk = LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs")
    logit_sk.fit(X_train_s, y_train)
    y_pred_l = logit_sk.predict(X_test_s)
    y_proba_l = logit_sk.predict_proba(X_test_s)[:, 1]

    metrics_l = {
        "AUC_ROC": roc_auc_score(y_test, y_proba_l),
        "AUC_PR": average_precision_score(y_test, y_proba_l),
        "Brier": brier_score_loss(y_test, y_proba_l),
        "Accuracy": accuracy_score(y_test, y_pred_l),
        "Precision": precision_score(y_test, y_pred_l),
        "Recall": recall_score(y_test, y_pred_l),
        "F1": f1_score(y_test, y_pred_l),
    }
    logit_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("logit", LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_l = cross_val_score(logit_pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    metrics_l["AUC_CV_mean"] = cv_l.mean()
    metrics_l["AUC_CV_std"] = cv_l.std()

    print(f"\n      Métricas Logit:")
    for k, v in metrics_l.items():
        print(f"        {k:12s}: {v:.4f}")

    # statsmodels
    print(f"\n      Estimando Logit con statsmodels...")
    X_train_sm = sm.add_constant(X_train_s)
    try:
        try:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=200, method="newton")
            method_used = "newton"
        except Exception:
            logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=500, method="lbfgs")
            method_used = "lbfgs"
        print(f"      Convergió con: {method_used}")
        print(f"      Pseudo R²: {logit_sm.prsquared:.4f}")
        print(f"      Log-likelihood: {logit_sm.llf:.2f}")
        print(f"      LLR p-value: {logit_sm.llr_pvalue:.4e}")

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
              .sort_values("p_value").head(20).round(4).to_string(index=False))
        print(f"\n      → {OUTDIR / (output_prefix + '_logit_coefs.csv')}")
        metrics_l["Pseudo_R2"] = logit_sm.prsquared
    except Exception as e:
        print(f"      ⚠ Error statsmodels: {e}")
        metrics_l["Pseudo_R2"] = np.nan

    # Random Forest
    print(f"\n      Estimando RF...")
    rf = RandomForestClassifier(
        n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred_r = rf.predict(X_test)
    y_proba_r = rf.predict_proba(X_test)[:, 1]

    metrics_r = {
        "AUC_ROC": roc_auc_score(y_test, y_proba_r),
        "AUC_PR": average_precision_score(y_test, y_proba_r),
        "Brier": brier_score_loss(y_test, y_proba_r),
        "Accuracy": accuracy_score(y_test, y_pred_r),
        "Precision": precision_score(y_test, y_pred_r),
        "Recall": recall_score(y_test, y_pred_r),
        "F1": f1_score(y_test, y_pred_r),
    }
    cv_r = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    metrics_r["AUC_CV_mean"] = cv_r.mean()
    metrics_r["AUC_CV_std"] = cv_r.std()

    print(f"\n      Métricas RF:")
    for k, v in metrics_r.items():
        print(f"        {k:12s}: {v:.4f}")

    # Permutation importance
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
    print(f"      Top 10:")
    print(importances_df.head(10).round(4).to_string(index=False))

    # Metrics
    metrics_table = pd.DataFrame([
        {"model": f"{model_label}_Logit", **metrics_l},
        {"model": f"{model_label}_RF", **metrics_r},
    ])
    metrics_table.to_csv(OUTDIR / f"{output_prefix}_metrics.csv", index=False)
    print(f"      → {OUTDIR / (output_prefix + '_metrics.csv')}")

    # Predicciones
    predictions_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred_logit": y_pred_l,
        "y_proba_logit": y_proba_l,
        "y_pred_rf": y_pred_r,
        "y_proba_rf": y_proba_r,
    })
    if "frn" in df_for_frn.columns:
        predictions_df.insert(0, "frn", df_for_frn.loc[X_test.index, "frn"].values)
    predictions_df.to_csv(OUTDIR / f"{output_prefix}_predictions.csv", index=False)

    # Gráficos
    fig, ax = plt.subplots(figsize=(7, 6))
    fpr_l, tpr_l, _ = roc_curve(y_test, y_proba_l)
    fpr_r, tpr_r, _ = roc_curve(y_test, y_proba_r)
    ax.plot(fpr_l, tpr_l, label=f"Logit (AUC={metrics_l['AUC_ROC']:.3f})", linewidth=2)
    ax.plot(fpr_r, tpr_r, label=f"RF (AUC={metrics_r['AUC_ROC']:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(f"ROC — {model_label}")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_roc_curve.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    pr_l, rc_l, _ = precision_recall_curve(y_test, y_proba_l)
    pr_r, rc_r, _ = precision_recall_curve(y_test, y_proba_r)
    ax.plot(rc_l, pr_l, label=f"Logit (AP={metrics_l['AUC_PR']:.3f})", linewidth=2)
    ax.plot(rc_r, pr_r, label=f"RF (AP={metrics_r['AUC_PR']:.3f})", linewidth=2)
    ax.axhline(y=y.mean(), color="k", linestyle="--", alpha=0.4)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"PR — {model_label}")
    ax.legend(loc="lower left"); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_pr_curve.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(10, max(6, len(X.columns) * 0.3)))
    sorted_imp = importances_df.sort_values("permutation_importance_mean", ascending=True)
    ax.barh(sorted_imp["feature"], sorted_imp["permutation_importance_mean"],
            xerr=sorted_imp["permutation_importance_std"], color="darkorange")
    ax.axvline(x=0, color="k", linestyle="--", alpha=0.3)
    ax.set_xlabel("Permutation Importance"); ax.set_title(f"RF Importance — {model_label}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(OUTDIR / f"{output_prefix}_feature_importance.png", dpi=120); plt.close()

    return {
        "model_label": model_label,
        "n_features": X.shape[1],
        "Logit_AUC_test": metrics_l["AUC_ROC"],
        "Logit_AUC_CV": metrics_l["AUC_CV_mean"],
        "Logit_Brier": metrics_l["Brier"],
        "Logit_Pseudo_R2": metrics_l.get("Pseudo_R2", np.nan),
        "RF_AUC_test": metrics_r["AUC_ROC"],
        "RF_AUC_CV": metrics_r["AUC_CV_mean"],
        "RF_Brier": metrics_r["Brier"],
    }


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {INPUT}...")
df = pd.read_csv(INPUT, low_memory=False)
print(f"      {len(df):,} filas × {len(df.columns)} cols")

all_features = (set(PRINCIPAL_CONTINUOUS) | set(PRINCIPAL_BINARY)
                | set(ROBUST_CONTINUOUS) | set(ROBUST_BINARY))
missing = [c for c in all_features if c not in df.columns]
if missing:
    raise ValueError(f"Columnas faltantes: {missing}")

print(f"\n[1.2] {OUTCOME}: {df[OUTCOME].sum():,} positivos ({df[OUTCOME].mean():.1%})")

cat_dummies = pd.get_dummies(df[CATEGORICAL_FEATURE], prefix="lag")
base_col = f"lag_{CATEGORICAL_BASE}"
if base_col in cat_dummies.columns:
    cat_dummies = cat_dummies.drop(columns=[base_col])
cat_dummies = cat_dummies.astype(int)
print(f"\n[1.3] Dummies: {list(cat_dummies.columns)}")


# ==============================================================================
# 2. MODELO PRINCIPAL v2
# ==============================================================================

section("2. MODELO PRINCIPAL v2 (A+B + PCA Grupo C + Financiero)")

print(f"\n[2.1] Imputación NaN:")
df_p = impute_nan(df, PRINCIPAL_CONTINUOUS, PRINCIPAL_BINARY)

X_principal = build_feature_matrix(df_p, PRINCIPAL_CONTINUOUS, PRINCIPAL_BINARY, cat_dummies)
y = df_p[OUTCOME].astype(int).values

print(f"\n[2.2] Feature matrix: {X_principal.shape}")
diagnose_vif(X_principal, "Principal v2")

print(f"\n[2.3] Entrenando modelos...")
result_principal = fit_and_evaluate(
    X_principal, y, PRINCIPAL_CONTINUOUS,
    model_label="v2", output_prefix="model_v2",
    df_for_frn=df_p,
)


# ==============================================================================
# 3. MODELO ROBUSTEZ v2
# ==============================================================================

section("3. MODELO ROBUSTEZ v2 (A+B + Grupo C crudas + Financiero)")

print(f"\n[3.1] Imputación NaN:")
df_r = impute_nan(df, ROBUST_CONTINUOUS, ROBUST_BINARY)

X_robust = build_feature_matrix(df_r, ROBUST_CONTINUOUS, ROBUST_BINARY, cat_dummies)

print(f"\n[3.2] Feature matrix: {X_robust.shape}")
diagnose_vif(X_robust, "Robustez v2")

print(f"\n[3.3] Entrenando modelos...")
result_robust = fit_and_evaluate(
    X_robust, y, ROBUST_CONTINUOUS,
    model_label="robust_v2", output_prefix="model_robust_v2",
    df_for_frn=df_r,
)


# ==============================================================================
# 4. SHAP — RECONCILIACIÓN LOGIT vs RF
# ==============================================================================

section("4. SHAP SOBRE MODELO PRINCIPAL v2")

print(f"\n[4.1] Re-entrenando RF principal para SHAP...")
X_p_train, X_p_test, y_p_train, y_p_test = train_test_split(
    X_principal, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
rf_shap = RandomForestClassifier(
    n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
)
rf_shap.fit(X_p_train, y_p_train)

try:
    import shap

    print(f"\n[4.2] Calculando SHAP values sobre test ({len(X_p_test)} firmas)...")
    explainer = shap.TreeExplainer(rf_shap)
    shap_raw = explainer.shap_values(X_p_test)
    if isinstance(shap_raw, list):
        shap_values = shap_raw[1]
    elif hasattr(shap_raw, "ndim") and shap_raw.ndim == 3:
        shap_values = shap_raw[:, :, 1]
    else:
        shap_values = shap_raw

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp_df = pd.DataFrame({
        "feature": X_principal.columns,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)

    print(f"\n[4.3] Importancia SHAP:")
    print(shap_imp_df.round(4).to_string(index=False))
    shap_imp_df.to_csv(OUTDIR / "shap_v2_importances.csv", index=False)

    # Reconciliación con Logit
    logit_path = OUTDIR / "model_v2_logit_coefs.csv"
    if logit_path.exists():
        logit_df = pd.read_csv(logit_path)
        logit_df = logit_df[logit_df["variable"] != "const"].copy()
        logit_df["abs_coef"] = logit_df["coef"].abs()
        recon = shap_imp_df.merge(
            logit_df[["variable", "abs_coef", "p_value", "sig"]],
            left_on="feature", right_on="variable", how="left"
        ).drop(columns=["variable"])
        recon["rank_shap"] = recon["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
        recon["rank_logit"] = recon["abs_coef"].rank(ascending=False, method="min").astype(int)
        recon["rank_delta"] = recon["rank_logit"] - recon["rank_shap"]
        recon_sorted = recon.sort_values("mean_abs_shap", ascending=False)

        print(f"\n[4.4] Tabla reconciliación Logit vs SHAP:")
        print(recon_sorted[["feature", "mean_abs_shap", "abs_coef", "p_value", "sig",
                             "rank_shap", "rank_logit", "rank_delta"]]
              .round(4).to_string(index=False))
        recon.to_csv(OUTDIR / "shap_v2_logit_reconciliation.csv", index=False)

        print(f"\n[4.5] Divergencias |rank_delta| > 2:")
        big = recon[recon["rank_delta"].abs() > 2].sort_values("rank_delta")
        if len(big) > 0:
            for _, r in big.iterrows():
                direction = "MÁS importante en Logit" if r["rank_delta"] < 0 else "MÁS importante en RF/SHAP"
                print(f"  {r['feature']:32s}: rank_L={r['rank_logit']:>2} vs rank_S={r['rank_shap']:>2} → {direction}")
        else:
            print(f"  (ninguna)")

    # Gráficos SHAP
    print(f"\n[4.6] Gráficos SHAP...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_p_test, feature_names=list(X_principal.columns),
                       show=False, max_display=len(X_principal.columns))
    plt.tight_layout()
    plt.savefig(OUTDIR / "shap_v2_summary_plot.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_p_test, feature_names=list(X_principal.columns),
                       plot_type="bar", show=False, max_display=len(X_principal.columns))
    plt.tight_layout()
    plt.savefig(OUTDIR / "shap_v2_bar_plot.png", dpi=120, bbox_inches="tight")
    plt.close()

    top4 = shap_imp_df.head(4)["feature"].tolist()
    print(f"      Dependence plots top 4: {top4}")
    for feat in top4:
        try:
            plt.figure(figsize=(7, 5))
            feat_idx = list(X_principal.columns).index(feat)
            shap.dependence_plot(feat_idx, shap_values, X_p_test,
                                  feature_names=list(X_principal.columns), show=False)
            plt.tight_layout()
            plt.savefig(OUTDIR / f"shap_v2_dependence_{feat}.png", dpi=120, bbox_inches="tight")
            plt.close()
        except Exception as e:
            print(f"      ⚠ {feat}: {e}")

    print(f"      → shap_v2_summary_plot.png, shap_v2_bar_plot.png, dependence_*")

except ImportError:
    print(f"      ⚠ SHAP no instalado. Instalar con: pip install shap")


# ==============================================================================
# 5. TABLA COMPARATIVA FINAL
# ==============================================================================

section("5. TABLA COMPARATIVA — baseline | model_final | model_v2 | robust_v2")


def load_metrics_csv(path: Path, label: str):
    if not path.exists():
        return None
    try:
        d = pd.read_csv(path)
        if "Logit" in d["model"].values:
            l = d[d["model"] == "Logit"].iloc[0]
            r = d[d["model"] == "RandomForest"].iloc[0]
        else:
            l = d[d["model"].str.endswith("_Logit")].iloc[0]
            r = d[d["model"].str.endswith("_RF")].iloc[0]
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


rows = []
rows.append(load_metrics_csv(OUTDIR / "baseline_clean_metrics.csv", "baseline_clean (A+B)"))
rows.append(load_metrics_csv(OUTDIR / "model_final_metrics.csv", "model_final (A+B+C, PCA)"))
rows.append(result_principal)  # model_v2 con financiero
rows.append(result_robust)     # robust_v2

rows = [r for r in rows if r is not None]
comparison_df = pd.DataFrame(rows)

cols_order = ["model_label", "n_features",
              "Logit_AUC_test", "Logit_AUC_CV", "Logit_Pseudo_R2", "Logit_Brier",
              "RF_AUC_test", "RF_AUC_CV", "RF_Brier"]
comparison_df = comparison_df[cols_order]
comparison_df.to_csv(OUTDIR / "model_comparison_v2.csv", index=False)

print("\n" + comparison_df.round(4).to_string(index=False))
print(f"\n→ {OUTDIR / 'model_comparison_v2.csv'}")


# ==============================================================================
# 6. RESUMEN
# ==============================================================================

section("RESUMEN")

# Aporte del bloque financiero (delta vs model_final)
model_final_metrics = load_metrics_csv(OUTDIR / "model_final_metrics.csv", "")
if model_final_metrics:
    delta_l = result_principal["Logit_AUC_test"] - model_final_metrics["Logit_AUC_test"]
    delta_r = result_principal["RF_AUC_test"] - model_final_metrics["RF_AUC_test"]
    delta_l_pr2 = (result_principal.get("Logit_Pseudo_R2", np.nan)
                    - model_final_metrics.get("Logit_Pseudo_R2", np.nan))

    print(f"""
Modelo PRINCIPAL v2:
  Features          : {result_principal['n_features']}
  Logit AUC test    : {result_principal['Logit_AUC_test']:.4f}
  Logit AUC CV      : {result_principal['Logit_AUC_CV']:.4f}
  Logit Pseudo R²   : {result_principal.get('Logit_Pseudo_R2', np.nan):.4f}
  RF    AUC test    : {result_principal['RF_AUC_test']:.4f}
  RF    AUC CV      : {result_principal['RF_AUC_CV']:.4f}

Aporte del bloque FINANCIERO (vs model_final A+B+C):
  ΔLogit AUC test   : {delta_l:+.4f}
  ΔRF AUC test      : {delta_r:+.4f}
  ΔLogit Pseudo R²  : {delta_l_pr2:+.4f}
""")

print(f"""
Outputs principales:
  ✓ model_v2_*           - modelo principal con bloque financiero
  ✓ model_robust_v2_*    - modelo robustez
  ✓ shap_v2_*            - análisis SHAP
  ✓ model_comparison_v2.csv

CIERRE DE COMPROMISOS HITO 3 (Freixas):
  ✓ Variables financieras iXBRL (compromiso original)
  ✓ PCA governance (model_final ya)
  ✓ SHAP reconciliación Logit vs RF (model_final ya, ahora actualizado)

Próximo paso: redacción del informe con todos los resultados.
""")
