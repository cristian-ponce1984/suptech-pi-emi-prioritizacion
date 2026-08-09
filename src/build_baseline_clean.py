"""
build_baseline_clean.py
========================
Baseline LIMPIO (Logit + Random Forest) para y_event sobre Grupo A+B reducido.

Diferencias vs build_baseline_models.py:
  1) Filtro: solo firmas con info CH completa (matched=True), n=2.889
     → elimina los 89 revoked-unmatched que causaban separación cuasi-perfecta
       en ch_data_missing (OR=3659, IC degenerado).
  2) Conjunto reducido a las variables significativas del baseline original:
       - regulatory_categories_count
       - is_small
       - years_authorized
       - incorporation_to_authorization_lag_bucket (dummies)
     Eliminadas (no significativas o redundantes):
       - license_complexity_index (p=0.16, redundante con reg_cat_count)
       - permission_history_volatility (p=0.95, corr=-0.88 con reg_cat_count)
       - recent_authorization_flag (p=0.21, redundante con years_authorized)
       - ch_data_missing (innecesaria tras filtro; era OR=3659 espurio)
       - is_emi (omitida ya en versión anterior; redundante)
  3) Sufijo _clean en outputs para preservar el baseline original como referencia.

Outputs:
  data/baseline_clean_metrics.csv
  data/baseline_clean_logit_coefs.csv
  data/baseline_clean_rf_importances.csv
  data/baseline_clean_predictions.csv
  data/baseline_clean_roc_curve.png
  data/baseline_clean_pr_curve.png
  data/baseline_clean_confusion_matrix.png
  data/baseline_clean_feature_importance.png

USO:
    python build_baseline_clean.py
"""

from __future__ import annotations

from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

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
import statsmodels.api as sm


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

INPUT = Path("data/dataset_step2_modeling.csv")
OUTDIR = Path("data")
OUTDIR.mkdir(exist_ok=True)

OUTCOME = "y_event"
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

CONTINUOUS_FEATURES = [
    "years_authorized",
    "regulatory_categories_count",
]

# Conjunto reducido tras diagnóstico del baseline original.
# Variables eliminadas y razón:
#   - license_complexity_index    (p=0.16, redundante con reg_cat_count)
#   - permission_history_volatility (p=0.95, corr=-0.88 con reg_cat_count)
#   - is_emi                       (lineal exacta en license_complexity_index, ya estaba omitida)
#   - recent_authorization_flag    (p=0.21, redundante con years_authorized continua)
#   - ch_data_missing              (OR=3659 espurio; resuelto vía filtro matched=True)
#   - negative_years_flag          (VIF=99 con lag_pre_incorporation, ya eliminada)
BINARY_FEATURES = [
    "is_small",
]

CATEGORICAL_FEATURE = "incorporation_to_authorization_lag_bucket"
CATEGORICAL_BASE = "mature_entry"  # categoría base (omitida)


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# 1. CARGA Y PREPARACIÓN
# ==============================================================================

section("1. CARGA Y PREPARACIÓN DE DATOS")

print(f"\n[1.1] Leyendo {INPUT}...")
df = pd.read_csv(INPUT, low_memory=False)
print(f"      Filas (universo step2_modeling): {len(df):,}")

# === FILTRO ESPECÍFICO DE LA VERSIÓN CLEAN ===
# Restringir a firmas con info CH completa para eliminar la separación
# cuasi-perfecta de los 89 revoked-unmatched (ch_data_missing causaba OR=3659).
print(f"\n[1.1b] Aplicando filtro: matched=True (info CH completa)...")
n_before = len(df)
df = df[df["matched"] == True].copy()
n_after = len(df)
print(f"       Eliminadas {n_before - n_after} firmas (revoked-unmatched).")
print(f"       Muestra final: {n_after:,}")

# Verificación de columnas necesarias
all_features_required = (
    [OUTCOME, "license_type", CATEGORICAL_FEATURE]
    + CONTINUOUS_FEATURES + BINARY_FEATURES
)
missing_cols = [c for c in all_features_required if c not in df.columns]
if missing_cols:
    raise ValueError(f"Columnas faltantes: {missing_cols}")

print(f"\n[1.2] Distribución de {OUTCOME}:")
print(df[OUTCOME].value_counts().to_string())
print(f"      Tasa de evento: {df[OUTCOME].mean():.1%}")


# ==============================================================================
# 2. IMPUTACIÓN DE NAN
# ==============================================================================

section("2. IMPUTACIÓN DE NAN")

print("\n[2.1] NaN antes de imputar:")
nan_summary = df[CONTINUOUS_FEATURES + BINARY_FEATURES].isna().sum()
print(nan_summary[nan_summary > 0].to_string() if nan_summary.sum() > 0 else "      (ninguno)")

# Imputación por mediana dentro de grupo license_type
print("\n[2.2] Imputando continuas con mediana por license_type...")
for col in CONTINUOUS_FEATURES:
    n_before = df[col].isna().sum()
    if n_before > 0:
        df[col] = df.groupby("license_type")[col].transform(
            lambda x: x.fillna(x.median())
        )
        # Si aún queda NaN (license_type entero sin datos), imputar con global
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
        print(f"      {col}: {n_before} imputados")

print("\n[2.3] Imputando binarias con 0 (asumimos ausencia = no señal)...")
for col in BINARY_FEATURES:
    n_before = df[col].isna().sum()
    if n_before > 0:
        df[col] = df[col].fillna(0).astype(int)
        print(f"      {col}: {n_before} imputados con 0")

print("\n[2.4] Verificación post-imputación:")
nan_after = df[CONTINUOUS_FEATURES + BINARY_FEATURES].isna().sum().sum()
print(f"      Total NaN: {nan_after}")


# ==============================================================================
# 3. CONSTRUCCIÓN DE MATRIZ DE FEATURES
# ==============================================================================

section("3. CONSTRUCCIÓN DE FEATURE MATRIX")

# Dummies para variable categórica (con base omitida)
print(f"\n[3.1] Generando dummies para {CATEGORICAL_FEATURE} (base = {CATEGORICAL_BASE})...")
cat_dummies = pd.get_dummies(df[CATEGORICAL_FEATURE], prefix="lag")
# Eliminar la base
base_col = f"lag_{CATEGORICAL_BASE}"
if base_col in cat_dummies.columns:
    cat_dummies = cat_dummies.drop(columns=[base_col])
    print(f"      Eliminada columna base: {base_col}")
print(f"      Dummies generadas: {list(cat_dummies.columns)}")

# Convertir bool a int para statsmodels
cat_dummies = cat_dummies.astype(int)

# Matriz de features completa
X = pd.concat([
    df[CONTINUOUS_FEATURES + BINARY_FEATURES].astype(float),
    cat_dummies.astype(float),
], axis=1)
y = df[OUTCOME].astype(int).values

print(f"\n[3.2] Dimensiones finales:")
print(f"      X: {X.shape[0]} filas × {X.shape[1]} features")
print(f"      y: {len(y)} con {y.sum()} eventos ({y.mean():.1%})")
print(f"\n      Features:")
for c in X.columns:
    print(f"        - {c}")

# Diagnóstico de multicolinealidad ANTES del modelado
print(f"\n[3.3] Diagnóstico de multicolinealidad (VIF):")
print(f"      VIF > 10 indica multicolinealidad severa; > 5 señal de alerta.")
from statsmodels.stats.outliers_influence import variance_inflation_factor
X_for_vif = X.copy()
X_for_vif["_const"] = 1.0
vif_data = []
for i, col in enumerate(X.columns):
    try:
        vif = variance_inflation_factor(X_for_vif.values, i)
        vif_data.append({"feature": col, "VIF": vif})
    except Exception:
        vif_data.append({"feature": col, "VIF": np.nan})
vif_df = pd.DataFrame(vif_data).sort_values("VIF", ascending=False)
print(vif_df.to_string(index=False))

# Verificación de singularidad: rango de la matriz
rank = np.linalg.matrix_rank(X.values)
print(f"\n      Rank de X: {rank} de {X.shape[1]} columnas")
if rank < X.shape[1]:
    print(f"      ⚠ Matriz no full-rank. Habrá problemas con statsmodels.")
else:
    print(f"      ✓ Matriz full-rank. Statsmodels debería funcionar.")


# ==============================================================================
# 4. TRAIN/TEST SPLIT
# ==============================================================================

section("4. TRAIN/TEST SPLIT 70/30 ESTRATIFICADO")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print(f"\n[4.1] Train: {len(X_train):,} ({y_train.sum()} eventos, {y_train.mean():.1%})")
print(f"[4.1] Test : {len(X_test):,} ({y_test.sum()} eventos, {y_test.mean():.1%})")


# ==============================================================================
# 5. ESTANDARIZACIÓN (continuas)
# ==============================================================================

section("5. ESTANDARIZACIÓN DE CONTINUAS (Z-score)")

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[CONTINUOUS_FEATURES] = scaler.fit_transform(X_train[CONTINUOUS_FEATURES])
X_test_scaled[CONTINUOUS_FEATURES] = scaler.transform(X_test[CONTINUOUS_FEATURES])

print(f"\n[5.1] Continuas estandarizadas con scaler fitteado en train.")
print(f"      Mean (train) post: {X_train_scaled[CONTINUOUS_FEATURES].mean().round(3).to_dict()}")
print(f"      Std (train) post : {X_train_scaled[CONTINUOUS_FEATURES].std().round(3).to_dict()}")


# ==============================================================================
# 6. LOGIT (sklearn para predicciones; statsmodels para inferencia)
# ==============================================================================

section("6. LOGISTIC REGRESSION")

print(f"\n[6.1] Estimando Logit con sklearn (L2, C=10, max_iter=2000)...")
logit_sk = LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs")
logit_sk.fit(X_train_scaled, y_train)
y_pred_logit = logit_sk.predict(X_test_scaled)
y_proba_logit = logit_sk.predict_proba(X_test_scaled)[:, 1]

# Métricas
auc_logit = roc_auc_score(y_test, y_proba_logit)
ap_logit = average_precision_score(y_test, y_proba_logit)
brier_logit = brier_score_loss(y_test, y_proba_logit)
acc_logit = accuracy_score(y_test, y_pred_logit)
prec_logit = precision_score(y_test, y_pred_logit)
rec_logit = recall_score(y_test, y_pred_logit)
f1_logit = f1_score(y_test, y_pred_logit)

print(f"\n[6.2] Métricas Logit (test):")
print(f"      AUC-ROC : {auc_logit:.4f}")
print(f"      AUC-PR  : {ap_logit:.4f}")
print(f"      Brier   : {brier_logit:.4f}")
print(f"      Accuracy: {acc_logit:.4f}")
print(f"      Precision: {prec_logit:.4f}")
print(f"      Recall  : {rec_logit:.4f}")
print(f"      F1      : {f1_logit:.4f}")

# Cross-validation
print(f"\n[6.3] Cross-validation ({CV_FOLDS}-fold estratificado, AUC-ROC):")
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
# Para CV, hay que rehacer scaling dentro de cada fold; usamos pipeline
from sklearn.pipeline import Pipeline
logit_cv_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("logit", LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE)),
])
# Solo escalar continuas — pero el pipeline simple aplica a todo. Como las binarias ya
# están en [0,1], escalarlas no rompe el modelo (solo cambia interpretación).
cv_scores_logit = cross_val_score(logit_cv_pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"      AUC mean: {cv_scores_logit.mean():.4f} ± {cv_scores_logit.std():.4f}")
print(f"      Folds   : {[f'{s:.4f}' for s in cv_scores_logit]}")

# Inferencia con statsmodels (coeficientes con SE, p-values, IC)
print(f"\n[6.4] Estimando Logit con statsmodels para inferencia...")
X_train_sm = sm.add_constant(X_train_scaled)

# Verificación adicional: rank en train
rank_train = np.linalg.matrix_rank(X_train_sm.values)
print(f"      Rank train: {rank_train} de {X_train_sm.shape[1]} columnas")

try:
    # Usamos newton primero; si falla, lbfgs como fallback
    try:
        logit_sm = sm.Logit(y_train, X_train_sm).fit(
            disp=0, maxiter=200, method="newton"
        )
        method_used = "newton"
    except Exception:
        logit_sm = sm.Logit(y_train, X_train_sm).fit(
            disp=0, maxiter=500, method="lbfgs"
        )
        method_used = "lbfgs"

    print(f"      Convergió con método: {method_used}")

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

    print(f"\n[6.5] Coeficientes Logit (con OR e IC 95%):")
    print(coefs_df[["variable", "coef", "p_value", "odds_ratio",
                    "or_ci_low", "or_ci_high", "sig"]].round(4).to_string(index=False))

    coefs_df.to_csv(OUTDIR / "baseline_clean_logit_coefs.csv", index=False)
    print(f"\n      → Guardado: {OUTDIR / 'baseline_clean_logit_coefs.csv'}")

    # Pseudo R² (McFadden)
    print(f"\n[6.6] Pseudo R² (McFadden): {logit_sm.prsquared:.4f}")
    print(f"      Log-likelihood: {logit_sm.llf:.2f}")
    print(f"      LLR p-value   : {logit_sm.llr_pvalue:.4e}")

except Exception as e:
    print(f"      ⚠ Error en statsmodels: {e}")
    print(f"      ⚠ Esto no afecta a las métricas Logit (calculadas vía sklearn).")
    print(f"      ⚠ Pero NO se generará baseline_clean_logit_coefs.csv con p-values.")
    coefs_df = pd.DataFrame()


# ==============================================================================
# 7. RANDOM FOREST
# ==============================================================================

section("7. RANDOM FOREST")

print(f"\n[7.1] Estimando RF (n_estimators=500, max_depth=None)...")
rf = RandomForestClassifier(
    n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1,
)
# RF no necesita escalar; usamos X originales
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

auc_rf = roc_auc_score(y_test, y_proba_rf)
ap_rf = average_precision_score(y_test, y_proba_rf)
brier_rf = brier_score_loss(y_test, y_proba_rf)
acc_rf = accuracy_score(y_test, y_pred_rf)
prec_rf = precision_score(y_test, y_pred_rf)
rec_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print(f"\n[7.2] Métricas RF (test):")
print(f"      AUC-ROC : {auc_rf:.4f}")
print(f"      AUC-PR  : {ap_rf:.4f}")
print(f"      Brier   : {brier_rf:.4f}")
print(f"      Accuracy: {acc_rf:.4f}")
print(f"      Precision: {prec_rf:.4f}")
print(f"      Recall  : {rec_rf:.4f}")
print(f"      F1      : {f1_rf:.4f}")

print(f"\n[7.3] Cross-validation RF (AUC-ROC):")
cv_scores_rf = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"      AUC mean: {cv_scores_rf.mean():.4f} ± {cv_scores_rf.std():.4f}")
print(f"      Folds   : {[f'{s:.4f}' for s in cv_scores_rf]}")

# Importancias
print(f"\n[7.4] Importancias RF:")
gini_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

print(f"\n      Gini importance (mean decrease in impurity):")
print(gini_imp.round(4).to_string())

print(f"\n[7.5] Permutation importance (test set, n_repeats=10)...")
perm_result = permutation_importance(
    rf, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
)
perm_imp = pd.Series(perm_result.importances_mean, index=X.columns).sort_values(ascending=False)
perm_std = pd.Series(perm_result.importances_std, index=X.columns)

importances_df = pd.DataFrame({
    "feature": X.columns,
    "gini_importance": rf.feature_importances_,
    "permutation_importance_mean": perm_result.importances_mean,
    "permutation_importance_std": perm_result.importances_std,
}).sort_values("gini_importance", ascending=False)

print(importances_df.round(4).to_string(index=False))
importances_df.to_csv(OUTDIR / "baseline_clean_rf_importances.csv", index=False)
print(f"\n      → Guardado: {OUTDIR / 'baseline_clean_rf_importances.csv'}")


# ==============================================================================
# 8. COMPARACIÓN LOGIT vs RF
# ==============================================================================

section("8. COMPARACIÓN LOGIT vs RANDOM FOREST")

comparison = pd.DataFrame([
    {"model": "Logit", "AUC_ROC": auc_logit, "AUC_PR": ap_logit, "Brier": brier_logit,
     "Accuracy": acc_logit, "Precision": prec_logit, "Recall": rec_logit, "F1": f1_logit,
     "AUC_CV_mean": cv_scores_logit.mean(), "AUC_CV_std": cv_scores_logit.std()},
    {"model": "RandomForest", "AUC_ROC": auc_rf, "AUC_PR": ap_rf, "Brier": brier_rf,
     "Accuracy": acc_rf, "Precision": prec_rf, "Recall": rec_rf, "F1": f1_rf,
     "AUC_CV_mean": cv_scores_rf.mean(), "AUC_CV_std": cv_scores_rf.std()},
])
print(comparison.round(4).to_string(index=False))
comparison.to_csv(OUTDIR / "baseline_clean_metrics.csv", index=False)
print(f"\n→ Guardado: {OUTDIR / 'baseline_clean_metrics.csv'}")


# ==============================================================================
# 9. PREDICCIONES DEL TEST (para análisis posterior, SHAP, etc.)
# ==============================================================================

section("9. EXPORTACIÓN DE PREDICCIONES")

predictions_df = pd.DataFrame({
    "y_true": y_test,
    "y_pred_logit": y_pred_logit,
    "y_proba_logit": y_proba_logit,
    "y_pred_rf": y_pred_rf,
    "y_proba_rf": y_proba_rf,
})
# Añadir frn de las firmas test si está disponible
if "frn" in df.columns:
    predictions_df.insert(0, "frn", df.loc[X_test.index, "frn"].values)

predictions_df.to_csv(OUTDIR / "baseline_clean_predictions.csv", index=False)
print(f"\n→ Guardado: {OUTDIR / 'baseline_clean_predictions.csv'}")
print(f"  ({len(predictions_df)} predicciones del test set)")


# ==============================================================================
# 10. GRÁFICOS
# ==============================================================================

section("10. GENERACIÓN DE GRÁFICOS")

# ROC curve
print("\n[10.1] ROC curve...")
fig, ax = plt.subplots(figsize=(7, 6))
fpr_logit, tpr_logit, _ = roc_curve(y_test, y_proba_logit)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)
ax.plot(fpr_logit, tpr_logit, label=f"Logit (AUC = {auc_logit:.3f})", linewidth=2)
ax.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.3f})", linewidth=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random (AUC = 0.500)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - Baseline Models (y_event)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTDIR / "baseline_clean_roc_curve.png", dpi=120)
plt.close()
print(f"      → Guardado: {OUTDIR / 'baseline_clean_roc_curve.png'}")

# PR curve
print("\n[10.2] Precision-Recall curve...")
fig, ax = plt.subplots(figsize=(7, 6))
prec_l, rec_l, _ = precision_recall_curve(y_test, y_proba_logit)
prec_r, rec_r, _ = precision_recall_curve(y_test, y_proba_rf)
ax.plot(rec_l, prec_l, label=f"Logit (AP = {ap_logit:.3f})", linewidth=2)
ax.plot(rec_r, prec_r, label=f"Random Forest (AP = {ap_rf:.3f})", linewidth=2)
ax.axhline(y=y.mean(), color="k", linestyle="--", alpha=0.4,
           label=f"Baseline (rate = {y.mean():.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve - Baseline Models (y_event)")
ax.legend(loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTDIR / "baseline_clean_pr_curve.png", dpi=120)
plt.close()
print(f"      → Guardado: {OUTDIR / 'baseline_clean_pr_curve.png'}")

# Confusion matrices
print("\n[10.3] Confusion matrices...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name, y_pred in [(axes[0], "Logit", y_pred_logit), (axes[1], "Random Forest", y_pred_rf)]:
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No event", "Event"])
    ax.set_yticklabels(["No event", "Event"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name} (cutoff=0.5)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUTDIR / "baseline_clean_confusion_matrix.png", dpi=120)
plt.close()
print(f"      → Guardado: {OUTDIR / 'baseline_clean_confusion_matrix.png'}")

# Feature importance plot (Gini + Permutation)
print("\n[10.4] Feature importance plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
gini_sorted = importances_df.sort_values("gini_importance", ascending=True)
perm_sorted = importances_df.sort_values("permutation_importance_mean", ascending=True)

axes[0].barh(gini_sorted["feature"], gini_sorted["gini_importance"], color="steelblue")
axes[0].set_xlabel("Gini Importance")
axes[0].set_title("Feature Importance (Mean Decrease in Impurity)")
axes[0].grid(axis="x", alpha=0.3)

axes[1].barh(perm_sorted["feature"], perm_sorted["permutation_importance_mean"],
             xerr=perm_sorted.set_index("feature").loc[perm_sorted["feature"], "permutation_importance_std"],
             color="darkorange")
axes[1].set_xlabel("Permutation Importance")
axes[1].set_title("Permutation Importance (Test Set, 10 repeats)")
axes[1].axvline(x=0, color="k", linestyle="--", alpha=0.3)
axes[1].grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig(OUTDIR / "baseline_clean_feature_importance.png", dpi=120)
plt.close()
print(f"      → Guardado: {OUTDIR / 'baseline_clean_feature_importance.png'}")


# ==============================================================================
# 11. CIERRE
# ==============================================================================

section("RESUMEN FINAL")

print(f"""
Outcome             : {OUTCOME}
Muestra             : {len(df):,} firmas
Tasa de evento      : {y.mean():.1%}
Features            : {X.shape[1]} ({len(CONTINUOUS_FEATURES)} continuas + {len(BINARY_FEATURES)} binarias + {len(cat_dummies.columns)} dummies)

Logit:
  AUC test          : {auc_logit:.4f}
  AUC CV (5-fold)   : {cv_scores_logit.mean():.4f} ± {cv_scores_logit.std():.4f}
  Brier             : {brier_logit:.4f}

Random Forest:
  AUC test          : {auc_rf:.4f}
  AUC CV (5-fold)   : {cv_scores_rf.mean():.4f} ± {cv_scores_rf.std():.4f}
  Brier             : {brier_rf:.4f}

Diferencia AUC      : {auc_rf - auc_logit:+.4f} ({"RF mejor" if auc_rf > auc_logit else "Logit mejor"})
""")

print("Outputs en data/:")
for f in [
    "baseline_clean_metrics.csv",
    "baseline_clean_logit_coefs.csv",
    "baseline_clean_rf_importances.csv",
    "baseline_clean_predictions.csv",
    "baseline_clean_roc_curve.png",
    "baseline_clean_pr_curve.png",
    "baseline_clean_confusion_matrix.png",
    "baseline_clean_feature_importance.png",
]:
    p = OUTDIR / f
    if p.exists():
        print(f"  ✓ {f}")

print()
print("Próximo paso: revisar coeficientes Logit, importancias RF, y comparar")
print("magnitudes. Si hay divergencia entre Logit y RF (esperable por feedback")
print("del Hito 3), se documenta para luego aplicar SHAP en el modelo final.\n")
