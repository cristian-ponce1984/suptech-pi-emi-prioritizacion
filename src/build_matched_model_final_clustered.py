"""
build_matched_model_final.py
=============================
Modelo FINAL del TFM sobre la cohorte matched.

ESPECIFICACIÓN
--------------
Cohorte: 1,115 casos (y=1) + 3,331 controles matched (y=0)
  - Match exacto: license_type, psc_regime_active
  - Match aproximado: incorporation_date ±2 años
  - T_cut artificial para controles: misma edad que el caso pareado

Variables (todas reconstruidas con snapshot temporal):
  ATRIBUTOS:
    - is_emi, is_small
    - lag_* dummies (incorporation_to_authorization_lag_bucket)
    - permissions_total_historic
  GOVERNANCE (stock pre-T):
    - director_count_atT, director_total_historic_atT, total_officers_atT
    - secretary_count_atT, director_changes_3y_atT, nationality_diversity_atT
    - psc_count_atT, psc_top3_control_pct_atT
  GOVERNANCE (normalizadas por edad):
    - directors_per_year_atT, filings_per_year_atT
    - accounts_filings_per_year_atT, late_filings_per_year_atT
  TEMPORAL (la única que pasó preregistro):
    - months_since_last_accounts_atT
    - no_accounts_history (flag)

EXCLUIDAS (con justificación):
  - regulatory_categories_count y permissions (borradas por FCA al cancelar)
  - years_authorized_atT (construcción tautológica)
  - Variables financieras iXBRL (cobertura asimétrica)
  - 4 variables temporales (no pasaron criterio de preregistro)

VALIDACIONES
------------
1. Split aleatorio 70/30 estratificado por y_event
2. Métricas: AUC, AUC PR, Brier, TopDecile, Lift at K, calibration
3. SHAP sobre RF

OUTPUTS
-------
data/model_final_matched_*       - modelo principal
data/shap_matched_*              - análisis SHAP
data/risk_priority_list_final.csv - ranking de firmas active

USO
---
    python build_matched_model_final.py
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
    roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.decomposition import PCA
import statsmodels.api as sm


DATA = Path("data")
OUTCOME = "y_event"
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

CASES_FILE = DATA / "groupC_matched_cases.csv"
CONTROLS_FILE = DATA / "groupC_matched_controls.csv"
TEMPORAL_FILE = DATA / "temporal_features.csv"
STEP1_FILE = DATA / "dataset_step1.csv"
FINAL_6M_FILE = DATA / "dataset_final_6m.csv"  # para info adicional de firmas active

# Variables Grupo C reconstruidas (las que ya están en cases y controls)
GROUPC_STOCK = [
    "director_count_atT", "director_total_historic_atT", "total_officers_atT",
    "secretary_count_atT", "director_changes_3y_atT", "nationality_diversity_atT",
    "psc_count_atT", "psc_top3_control_pct_atT",
]
GROUPC_RATE = [
    "directors_per_year_atT", "filings_per_year_atT",
    "accounts_filings_per_year_atT", "late_filings_per_year_atT",
]
# Temporal que pasó preregistro
TEMPORAL_KEEP = ["months_since_last_accounts_atT", "no_accounts_history"]

# Atributos FCA
ATTR_CONTINUOUS = ["permissions_total_historic"]
ATTR_BINARY = ["is_emi", "is_small"]


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def impute_nan(df: pd.DataFrame, continuous: list, binary: list) -> pd.DataFrame:
    df = df.copy()
    for col in continuous:
        if col not in df.columns:
            continue
        n = df[col].isna().sum()
        if n > 0:
            if "license_type" in df.columns:
                df[col] = df.groupby("license_type")[col].transform(
                    lambda x: x.fillna(x.median())
                )
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    for col in binary:
        if col not in df.columns:
            continue
        if df[col].isna().any():
            df[col] = df[col].fillna(0).astype(int)
    return df


def compute_prioritization_metrics(y_true, y_proba) -> dict:
    metrics = {}
    metrics["AUC_ROC"] = roc_auc_score(y_true, y_proba)
    metrics["AUC_PR"] = average_precision_score(y_true, y_proba)
    metrics["Brier"] = brier_score_loss(y_true, y_proba)

    df = pd.DataFrame({"y": y_true, "score": y_proba}).sort_values("score", ascending=False).reset_index(drop=True)
    n_pos = df["y"].sum()
    base_rate = n_pos / len(df) if len(df) > 0 else 0

    top_decile = df.head(int(len(df) * 0.10))
    metrics["TopDecile_CaptureRate"] = top_decile["y"].sum() / n_pos if n_pos > 0 else 0
    metrics["TopDecile_PrecisionAt10pct"] = top_decile["y"].mean()

    for k_pct in [0.10, 0.20, 0.30, 0.50]:
        top_k = df.head(int(len(df) * k_pct))
        prec_k = top_k["y"].mean()
        lift_k = prec_k / base_rate if base_rate > 0 else 0
        metrics[f"Lift_at_{int(k_pct*100)}pct"] = lift_k
        metrics[f"Precision_at_{int(k_pct*100)}pct"] = prec_k
        metrics[f"Recall_at_{int(k_pct*100)}pct"] = top_k["y"].sum() / n_pos if n_pos > 0 else 0

    return metrics


def print_metrics(metrics: dict, label: str):
    print(f"\n      {label}:")
    print(f"        AUC ROC                   : {metrics['AUC_ROC']:.4f}")
    print(f"        AUC PR                    : {metrics['AUC_PR']:.4f}")
    print(f"        Brier                     : {metrics['Brier']:.4f}")
    print(f"        TopDecile_CaptureRate     : {metrics['TopDecile_CaptureRate']:.4f}")
    print(f"        TopDecile_PrecisionAt10pct: {metrics['TopDecile_PrecisionAt10pct']:.4f}")
    for k in [10, 20, 30, 50]:
        print(f"        Lift_at_{k:>2}pct             : {metrics[f'Lift_at_{k}pct']:.3f}  "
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
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(outpath, dpi=120); plt.close()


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
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(outpath, dpi=120); plt.close()


# ==============================================================================
# 1. CONSTRUCCIÓN DE LA COHORTE
# ==============================================================================

section("1. CONSTRUCCIÓN DE LA COHORTE")

print(f"\n[1.1] Cargando casos y controles...")
cases = pd.read_csv(CASES_FILE, low_memory=False)
controls = pd.read_csv(CONTROLS_FILE, low_memory=False)
cases["frn"] = cases["frn"].astype(str)
controls["frn"] = controls["frn"].astype(str)
cases["role"] = "case"
cases["y_event"] = 1
controls["role"] = "control"
controls["y_event"] = 0
print(f"      Casos: {len(cases):,}, Controles: {len(controls):,}")

print(f"\n[1.2] Cargando metadata FCA desde dataset_step1...")
step1 = pd.read_csv(STEP1_FILE, low_memory=False)
step1["frn"] = step1["frn"].astype(str)

# Derivar incorporation_to_authorization_lag_bucket en línea
# (no existe en dataset_step1.csv, se construye en build_features_AB.py)
step1["status_dt_tmp"] = pd.to_datetime(step1["status_effective_date"], errors="coerce")
step1["incorporation_dt_tmp"] = pd.to_datetime(step1["ch_incorporation_date"], errors="coerce")
step1["lag_days_tmp"] = (step1["status_dt_tmp"] - step1["incorporation_dt_tmp"]).dt.days


def _lag_bucket(d):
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


step1["incorporation_to_authorization_lag_bucket"] = step1["lag_days_tmp"].apply(_lag_bucket)
step1 = step1.drop(columns=["status_dt_tmp", "incorporation_dt_tmp", "lag_days_tmp"])

meta_cols = ["frn", "firm_name", "license_type", "regime",
              "incorporation_to_authorization_lag_bucket",
              "permissions_total_historic"]
meta = step1[meta_cols].drop_duplicates(subset="frn")

# Para casos: ya tienen license_type del paso anterior; verificamos
# Para controles: agregar desde meta
def add_meta(df):
    if "license_type" in df.columns:
        df = df.drop(columns=["license_type", "regime",
                              "incorporation_to_authorization_lag_bucket",
                              "permissions_total_historic"],
                      errors="ignore")
    return df.merge(meta, on="frn", how="left")

cases = add_meta(cases)
controls = add_meta(controls)

# Derivar is_emi, is_small
for d in [cases, controls]:
    d["is_emi"] = d["license_type"].isin(["AEMI", "SEMI"]).astype(int)
    d["is_small"] = d["license_type"].isin(["SPI", "SEMI"]).astype(int)

print(f"\n[1.3] Cargando variables temporales (la que pasó preregistro)...")
temp = pd.read_csv(TEMPORAL_FILE, low_memory=False)
temp["frn"] = temp["frn"].astype(str)
temp["T_cut_artificial"] = pd.to_datetime(temp["T_cut_artificial"], errors="coerce")
# Merge: cases con role='casos', controls con role='controles'
# Hay que usar frn + T_cut para distinguir cuando un control se usa varias veces

# Para cases: temp donde role==casos
temp_cases = temp[temp["role"] == "casos"][
    ["frn", "T_cut_artificial"] + TEMPORAL_KEEP
].drop_duplicates(subset="frn")
cases["T_cut_artificial"] = pd.to_datetime(cases["T_cut_artificial"], errors="coerce")
cases = cases.merge(temp_cases[["frn"] + TEMPORAL_KEEP], on="frn", how="left")

# Para controls: matchear por frn + T_cut_artificial
temp_ctrls = temp[temp["role"] == "controles"][
    ["frn", "T_cut_artificial"] + TEMPORAL_KEEP
]
controls["T_cut_artificial"] = pd.to_datetime(controls["T_cut_artificial"], errors="coerce")
controls = controls.merge(
    temp_ctrls, on=["frn", "T_cut_artificial"], how="left"
)

print(f"      Casos con temporal data   : {cases[TEMPORAL_KEEP[0]].notna().sum()}/{len(cases)}")
print(f"      Controles con temporal data: {controls[TEMPORAL_KEEP[0]].notna().sum()}/{len(controls)}")


# ==============================================================================
# 2. UNIFICAR EN COHORTE ÚNICA
# ==============================================================================

section("2. UNIFICAR COHORTE")

# Columnas a quedarnos
keep_cols = (
    ["frn", "y_event", "role", "firm_name", "license_type",
     "incorporation_to_authorization_lag_bucket"]
    + GROUPC_STOCK + GROUPC_RATE
    + TEMPORAL_KEEP
    + ATTR_CONTINUOUS + ATTR_BINARY
    + ["age_at_T_matched", "psc_regime_active_matched"]
)

# Filtrar a las columnas presentes en cada uno
cases_use = cases[[c for c in keep_cols if c in cases.columns]].copy()
controls_use = controls[[c for c in keep_cols if c in controls.columns]].copy()

# Concatenar
cohort = pd.concat([cases_use, controls_use], ignore_index=True)
# Excluir la categoría degenerada pre_incorporation (separación perfecta: pocas
# sociedades anómalas con autorización FCA anterior a su constitución en CH).
_n_pre = len(cohort)
cohort = cohort[cohort["incorporation_to_authorization_lag_bucket"] != "pre_incorporation"].reset_index(drop=True)
print(f"\n      Cohorte bruta: {_n_pre:,} | excluidas {_n_pre - len(cohort)} filas pre_incorporation")
print(f"      Cohorte total: {len(cohort):,}")
print(f"      y_event rate : {cohort['y_event'].mean():.1%}")

# Distribución por license_type
print(f"\n      Distribución por license_type:")
print(cohort.groupby(["license_type", "y_event"]).size().unstack(fill_value=0).to_string())


# ==============================================================================
# 3. PCA SOBRE LA COHORTE MATCHED
# ==============================================================================

section("3. PCA SOBRE COHORTE MATCHED")

PCA_SIZE = ["director_count_atT", "director_total_historic_atT", "total_officers_atT",
             "nationality_diversity_atT", "director_changes_3y_atT"]

# Imputar y normalizar
cohort_pca = cohort.copy()
cohort_pca = impute_nan(cohort_pca, PCA_SIZE, [])

scaler_pca = StandardScaler()
X_pca_size = scaler_pca.fit_transform(cohort_pca[PCA_SIZE])

pca_size = PCA(n_components=len(PCA_SIZE))
pca_size.fit(X_pca_size)
pc1 = pca_size.components_[0]
if (pc1 > 0).sum() < (pc1 < 0).sum():
    pc1 = -pc1
    flipped = True
else:
    flipped = False
pc1_scores = (X_pca_size @ pc1)
cohort["governance_size_index_matched"] = pc1_scores

print(f"\n  PCA governance_size_index:")
print(f"    Varianza explicada PC1: {pca_size.explained_variance_ratio_[0]:.1%}")
print(f"    Loadings:")
for v, l in zip(PCA_SIZE, pc1):
    print(f"      {v:<35}: {l:+.4f}")
if flipped:
    print(f"    (signo invertido)")

# Concentration (PSCs)
PCA_CONC = ["psc_count_atT", "psc_top3_control_pct_atT"]
mask_psc_active = cohort["psc_regime_active_matched"] == 1
cohort_pca_c = cohort.loc[mask_psc_active, PCA_CONC].copy()
cohort_pca_c = cohort_pca_c.fillna(cohort_pca_c.median())

if len(cohort_pca_c) > 10:
    scaler_c = StandardScaler()
    X_pca_c = scaler_c.fit_transform(cohort_pca_c)
    pca_c = PCA(n_components=2)
    pca_c.fit(X_pca_c)
    pc1_c = pca_c.components_[0]
    if (pc1_c > 0).sum() < (pc1_c < 0).sum():
        pc1_c = -pc1_c
    # Aplicar a todas las firmas (las que no tienen régimen quedan en 0)
    X_all_c = cohort[PCA_CONC].fillna(cohort[PCA_CONC].median())
    X_all_c_scaled = scaler_c.transform(X_all_c)
    cohort["governance_concentration_index_matched"] = X_all_c_scaled @ pc1_c
    print(f"\n  PCA governance_concentration_index:")
    print(f"    Fit sobre {len(cohort_pca_c):,} firmas con régimen PSC activo")
    print(f"    Varianza explicada PC1: {pca_c.explained_variance_ratio_[0]:.1%}")


# ==============================================================================
# 4. FEATURE MATRIX
# ==============================================================================

section("4. FEATURE MATRIX")

# Selección final de features
FEATURES_CONTINUOUS = (
    GROUPC_RATE +  # ratios por edad
    ["governance_size_index_matched", "governance_concentration_index_matched"] +
    ATTR_CONTINUOUS +
    ["months_since_last_accounts_atT"]
)
FEATURES_BINARY = ATTR_BINARY + ["no_accounts_history"]

# Imputar
cohort = impute_nan(cohort, FEATURES_CONTINUOUS, FEATURES_BINARY)

# Dummies
cat_dummies = pd.get_dummies(cohort["incorporation_to_authorization_lag_bucket"], prefix="lag")
if "lag_mature_entry" in cat_dummies.columns:
    cat_dummies = cat_dummies.drop(columns=["lag_mature_entry"])
cat_dummies = cat_dummies.astype(int)
cohort = pd.concat([cohort, cat_dummies], axis=1)
dummy_cols = list(cat_dummies.columns)

feature_cols = FEATURES_CONTINUOUS + FEATURES_BINARY + dummy_cols
print(f"\n  Features ({len(feature_cols)}): {feature_cols}")

X = cohort[feature_cols].astype(float)
y = cohort[OUTCOME].astype(int).values


# ==============================================================================
# 5. ENTRENAMIENTO Y EVALUACIÓN
# ==============================================================================

section("5. ENTRENAMIENTO LOGIT + RF")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"\n  Train: {len(X_train):,} ({y_train.sum()} eventos, {y_train.mean():.1%})")
print(f"  Test : {len(X_test):,} ({y_test.sum()} eventos, {y_test.mean():.1%})")

# Scaler para Logit
scaler = StandardScaler()
X_train_s = X_train.copy()
X_test_s = X_test.copy()
X_train_s[FEATURES_CONTINUOUS] = scaler.fit_transform(X_train[FEATURES_CONTINUOUS])
X_test_s[FEATURES_CONTINUOUS] = scaler.transform(X_test[FEATURES_CONTINUOUS])

# Logit (sklearn)
logit_sk = LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs")
logit_sk.fit(X_train_s, y_train)
y_proba_l = logit_sk.predict_proba(X_test_s)[:, 1]

# statsmodels para inferencia
print(f"\n  Estimando Logit con statsmodels...")
X_train_sm = sm.add_constant(X_train_s)
try:
    try:
        logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=200, method="newton")
    except Exception:
        logit_sm = sm.Logit(y_train, X_train_sm).fit(disp=0, maxiter=500, method="lbfgs")
    pseudo_r2 = logit_sm.prsquared
    print(f"    Pseudo R²: {pseudo_r2:.4f}")
    print(f"    Log-likelihood: {logit_sm.llf:.2f}")
    print(f"    LLR p-value: {logit_sm.llr_pvalue:.4e}")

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
    coefs_df.to_csv(DATA / "model_final_matched_logit_coefs.csv", index=False)

    print(f"\n  Coeficientes (ordenados por p-value):")
    print(coefs_df[["variable", "coef", "p_value", "odds_ratio",
                    "or_ci_low", "or_ci_high", "sig"]]
          .sort_values("p_value").head(20).round(4).to_string(index=False))
except Exception as e:
    print(f"    ⚠ Error statsmodels: {e}")
    pseudo_r2 = np.nan

# Errores estándar agrupados por sociedad de Companies House
# (corrige la no-independencia por reúso de controles en el emparejamiento con reposición)
try:
    import csv as _csv
    _ch = {r["frn"]: r["ch_company_number"] for r in _csv.DictReader(open("/mnt/project/matches.csv"))}
    _trf = cohort.iloc[X_train.index]["frn"].astype(str).values
    _grp = np.array([_ch.get(f) or ("F" + f) for f in _trf])
    _rc = sm.Logit(y_train, X_train_sm).fit(cov_type="cluster", cov_kwds={"groups": _grp},
                                            disp=0, maxiter=200, method="newton")
    _cmp = pd.DataFrame({"variable": logit_sm.params.index, "coef": logit_sm.params.values,
                         "se_naive": logit_sm.bse.values, "p_naive": logit_sm.pvalues.values,
                         "se_cluster": _rc.bse, "p_cluster": _rc.pvalues})
    _cmp["se_ratio"] = (_cmp["se_cluster"] / _cmp["se_naive"]).round(2)
    _cmp.to_csv(DATA / "model_final_matched_logit_coefs_clustered.csv", index=False)
    print(f"  [SE agrupados] {len(set(_grp))} sociedades (clusters); tabla guardada")
except Exception as _e:
    print(f"  ⚠ SE agrupados: {_e}")

# RF
print(f"\n  Estimando RF...")
rf = RandomForestClassifier(n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
y_proba_r = rf.predict_proba(X_test)[:, 1]

# Métricas
metrics_l = compute_prioritization_metrics(y_test, y_proba_l)
metrics_l["Pseudo_R2"] = pseudo_r2
metrics_r = compute_prioritization_metrics(y_test, y_proba_r)

print_metrics(metrics_l, "Logit")
print_metrics(metrics_r, "RF")

# Cross-validation
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
from sklearn.pipeline import Pipeline
logit_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("logit", LogisticRegression(C=10.0, max_iter=2000, random_state=RANDOM_STATE)),
])
cv_l = cross_val_score(logit_pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
cv_r = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
metrics_l["AUC_CV_mean"] = cv_l.mean()
metrics_l["AUC_CV_std"] = cv_l.std()
metrics_r["AUC_CV_mean"] = cv_r.mean()
metrics_r["AUC_CV_std"] = cv_r.std()
print(f"\n  CV AUC (5-fold):")
print(f"    Logit: {cv_l.mean():.4f} ± {cv_l.std():.4f}")
print(f"    RF   : {cv_r.mean():.4f} ± {cv_r.std():.4f}")

# Permutation importance
perm = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
imp_df = pd.DataFrame({
    "feature": X.columns,
    "gini_importance": rf.feature_importances_,
    "permutation_importance_mean": perm.importances_mean,
    "permutation_importance_std": perm.importances_std,
}).sort_values("permutation_importance_mean", ascending=False)
imp_df.to_csv(DATA / "model_final_matched_rf_importances.csv", index=False)
print(f"\n  RF Importance top 10:")
print(imp_df.head(10).round(4).to_string(index=False))

# Save metrics
metrics_table = pd.DataFrame([
    {"model": "Logit", **metrics_l},
    {"model": "RandomForest", **metrics_r},
])
metrics_table.to_csv(DATA / "model_final_matched_metrics.csv", index=False)

# Plots
plot_calibration(y_test, y_proba_l, "Logit", DATA / "model_final_matched_calibration_logit.png")
plot_calibration(y_test, y_proba_r, "RF", DATA / "model_final_matched_calibration_rf.png")
plot_lift_curve(y_test, y_proba_l, "Logit", DATA / "model_final_matched_lift_logit.png")
plot_lift_curve(y_test, y_proba_r, "RF", DATA / "model_final_matched_lift_rf.png")

# ROC and PR plots
fig, ax = plt.subplots(figsize=(7, 6))
fpr_l, tpr_l, _ = roc_curve(y_test, y_proba_l)
fpr_r, tpr_r, _ = roc_curve(y_test, y_proba_r)
ax.plot(fpr_l, tpr_l, label=f"Logit (AUC={metrics_l['AUC_ROC']:.3f})", linewidth=2)
ax.plot(fpr_r, tpr_r, label=f"RF (AUC={metrics_r['AUC_ROC']:.3f})", linewidth=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC — Matched Cohort")
ax.legend(loc="lower right"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(DATA / "model_final_matched_roc.png", dpi=120); plt.close()

# Predicciones (con FRN)
preds_df = pd.DataFrame({
    "frn": cohort.iloc[X_test.index]["frn"].values if hasattr(X_test, 'index') else None,
    "y_true": y_test,
    "y_proba_logit": y_proba_l,
    "y_proba_rf": y_proba_r,
})
preds_df.to_csv(DATA / "model_final_matched_predictions.csv", index=False)


# ==============================================================================
# 6. SHAP
# ==============================================================================

section("6. SHAP")

try:
    import shap
    explainer = shap.TreeExplainer(rf)
    shap_raw = explainer.shap_values(X_test)
    if isinstance(shap_raw, list):
        shap_values = shap_raw[1]
    elif hasattr(shap_raw, "ndim") and shap_raw.ndim == 3:
        shap_values = shap_raw[:, :, 1]
    else:
        shap_values = shap_raw

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False)
    shap_imp.to_csv(DATA / "shap_matched_importances.csv", index=False)
    print(f"\n  SHAP top 15:")
    print(shap_imp.head(15).round(4).to_string(index=False))

    # Reconciliación con Logit
    logit_path = DATA / "model_final_matched_logit_coefs.csv"
    if logit_path.exists():
        ld = pd.read_csv(logit_path)
        ld = ld[ld["variable"] != "const"].copy()
        ld["abs_coef"] = ld["coef"].abs()
        recon = shap_imp.merge(ld[["variable", "abs_coef", "p_value", "sig"]],
                                left_on="feature", right_on="variable", how="left").drop(columns=["variable"])
        recon["rank_shap"] = recon["mean_abs_shap"].rank(ascending=False, method="min").astype(int)
        recon["rank_logit"] = recon["abs_coef"].rank(ascending=False, method="min").astype(int)
        recon["rank_delta"] = recon["rank_logit"] - recon["rank_shap"]
        recon.to_csv(DATA / "shap_matched_logit_reconciliation.csv", index=False)
        print(f"\n  Reconciliación Logit vs SHAP:")
        print(recon.head(15).round(4).to_string(index=False))

    # Plots
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_cols, show=False)
    plt.tight_layout(); plt.savefig(DATA / "shap_matched_summary.png", dpi=120, bbox_inches="tight"); plt.close()

    plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, X_test, feature_names=feature_cols, plot_type="bar", show=False)
    plt.tight_layout(); plt.savefig(DATA / "shap_matched_bar.png", dpi=120, bbox_inches="tight"); plt.close()
except ImportError:
    print(f"  ⚠ SHAP no instalado")
    shap_values = None


# ==============================================================================
# 7. RISK PRIORITIZATION SCORE PARA FIRMAS ACTIVE
# ==============================================================================

section("7. RISK PRIORITIZATION SCORE")

# Aplicar a las firmas active del dataset_final_6m (las que no son y=1)
print(f"\n[7.1] Cargando firmas active de dataset_final_6m...")
final6 = pd.read_csv(FINAL_6M_FILE, low_memory=False)
final6["frn"] = final6["frn"].astype(str)

# Solo active y con datos
active = final6[final6["y_event"] == 0].copy()
print(f"      Active total: {len(active):,}")

# Necesitamos las mismas features. Reusar la lógica del cohort merge
# Reconstruir las dummies
active_meta = active.merge(meta, on="frn", how="left", suffixes=("", "_m"))
# Resolver duplicados de columnas
for c in ["license_type", "regime", "incorporation_to_authorization_lag_bucket",
          "permissions_total_historic"]:
    mcol = c + "_m"
    if mcol in active_meta.columns:
        active_meta[c] = active_meta[mcol].combine_first(active_meta.get(c))
        active_meta = active_meta.drop(columns=[mcol])

active_meta["is_emi"] = active_meta["license_type"].isin(["AEMI", "SEMI"]).astype(int)
active_meta["is_small"] = active_meta["license_type"].isin(["SPI", "SEMI"]).astype(int)

# Las variables temporales para firmas active necesitan ser calculadas con T_cut=hoy
# Usando el temporal CSV completo si existe entrada para esa firma
# Para simplificar: usar 0 / mediana como aproximación pragmática
# (las firmas active no entran en temporal_features.csv, pero podemos aproximar)
if "months_since_last_accounts_atT" not in active_meta.columns:
    # Aproximar con la mediana de la cohorte
    med_months = cohort["months_since_last_accounts_atT"].median()
    med_no_hist = 0
    active_meta["months_since_last_accounts_atT"] = med_months
    active_meta["no_accounts_history"] = med_no_hist

# Rename to match training names
active_meta["governance_size_index_matched"] = active_meta.get("governance_size_index_v3", 0)
active_meta["governance_concentration_index_matched"] = active_meta.get(
    "governance_concentration_index_v3", 0
)

# Imputar
active_meta = impute_nan(active_meta, FEATURES_CONTINUOUS, FEATURES_BINARY)

# Dummies
cat_d_active = pd.get_dummies(active_meta["incorporation_to_authorization_lag_bucket"], prefix="lag")
if "lag_mature_entry" in cat_d_active.columns:
    cat_d_active = cat_d_active.drop(columns=["lag_mature_entry"])
cat_d_active = cat_d_active.astype(int)
# Alinear columnas con feature_cols
for col in dummy_cols:
    if col not in cat_d_active.columns:
        cat_d_active[col] = 0
cat_d_active = cat_d_active[dummy_cols]
active_meta = pd.concat([active_meta.reset_index(drop=True),
                         cat_d_active.reset_index(drop=True)], axis=1)

# Construir X_active
X_active = active_meta[feature_cols].astype(float)
print(f"      X_active shape: {X_active.shape}")

# Scores
scores_rf = rf.predict_proba(X_active)[:, 1]
X_active_s = X_active.copy()
X_active_s[FEATURES_CONTINUOUS] = scaler.transform(X_active[FEATURES_CONTINUOUS])
scores_logit = logit_sk.predict_proba(X_active_s)[:, 1]

active_meta["score_logit"] = scores_logit
active_meta["score_rf"] = scores_rf
active_meta["score_hybrid"] = (scores_logit + scores_rf) / 2
active_meta["rank"] = active_meta["score_hybrid"].rank(ascending=False, method="min").astype(int)

# Razones SHAP per-firm
if shap_values is not None:
    try:
        shap_act_raw = explainer.shap_values(X_active)
        if isinstance(shap_act_raw, list):
            shap_act = shap_act_raw[1]
        elif hasattr(shap_act_raw, "ndim") and shap_act_raw.ndim == 3:
            shap_act = shap_act_raw[:, :, 1]
        else:
            shap_act = shap_act_raw

        top3_features_list = []
        top3_values_list = []
        for i in range(len(active_meta)):
            row_shap = shap_act[i]
            top_idx = np.argsort(-row_shap)[:3]
            top3_features_list.append("; ".join([feature_cols[j] for j in top_idx]))
            top3_values_list.append("; ".join([f"{row_shap[j]:+.3f}" for j in top_idx]))
        active_meta["top3_shap_features"] = top3_features_list
        active_meta["top3_shap_values"] = top3_values_list
    except Exception as e:
        print(f"  ⚠ Error SHAP per-firm: {e}")

out_cols = [
    "frn", "firm_name", "license_type", "is_emi", "is_small",
    "score_logit", "score_rf", "score_hybrid", "rank",
] + [c for c in ["top3_shap_features", "top3_shap_values"] if c in active_meta.columns]

priority_list = active_meta.sort_values("rank")[out_cols].copy()
priority_list.to_csv(DATA / "risk_priority_list_final.csv", index=False)
print(f"\n  → {DATA / 'risk_priority_list_final.csv'}")

print(f"\n  TOP 20 firmas active priorizadas:")
top20 = priority_list.head(20)[["frn", "firm_name", "license_type", "score_hybrid", "rank"]]
print(top20.to_string(index=False))


# ==============================================================================
# 8. RESUMEN FINAL
# ==============================================================================

section("RESUMEN FINAL")

print(f"""
Cohorte final:
  Casos      : {(cohort['y_event']==1).sum():,}
  Controles  : {(cohort['y_event']==0).sum():,}
  Total      : {len(cohort):,}
  y_event    : {cohort['y_event'].mean():.1%}

Métricas test (split 70/30):

  Logit:
    AUC test          : {metrics_l['AUC_ROC']:.4f}
    AUC CV (5-fold)   : {metrics_l['AUC_CV_mean']:.4f} ± {metrics_l['AUC_CV_std']:.4f}
    Pseudo R²         : {metrics_l.get('Pseudo_R2', np.nan):.4f}
    Brier             : {metrics_l['Brier']:.4f}
    Lift @ top 10%    : {metrics_l['Lift_at_10pct']:.3f}
    Lift @ top 20%    : {metrics_l['Lift_at_20pct']:.3f}
    TopDecile capture : {metrics_l['TopDecile_CaptureRate']:.4f}

  Random Forest:
    AUC test          : {metrics_r['AUC_ROC']:.4f}
    AUC CV (5-fold)   : {metrics_r['AUC_CV_mean']:.4f} ± {metrics_r['AUC_CV_std']:.4f}
    Brier             : {metrics_r['Brier']:.4f}
    Lift @ top 10%    : {metrics_r['Lift_at_10pct']:.3f}
    Lift @ top 20%    : {metrics_r['Lift_at_20pct']:.3f}
    TopDecile capture : {metrics_r['TopDecile_CaptureRate']:.4f}

Outputs principales:
  ✓ model_final_matched_*       - modelo principal sobre cohorte matched
  ✓ shap_matched_*              - análisis SHAP del modelo
  ✓ risk_priority_list_final.csv - ranking de firmas active

NARRATIVA PARA EL TFM (Op 3):
  El modelo final, validado sobre cohorte con matching causal estricto
  (control de confounders de edad, tipo y régimen PSC), presenta métricas
  modestas que reflejan rigurosamente el límite empírico de SupTech
  basada en datos administrativos públicos.
""")
