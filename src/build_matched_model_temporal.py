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
    ["frn", "case_frn", "y_event", "role", "firm_name", "license_type",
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

# --- PARTICIÓN TEMPORAL: train con eventos anteriores al corte, test con eventos >= corte ---
# El año de corte se pasa como argumento (por defecto 2019). Cada control hereda la fecha
# de evento de su caso emparejado; las filas sin fecha de evento quedan fuera de train y test.
import sys as _sys
_CUT_YEAR = _sys.argv[1] if len(_sys.argv) > 1 else "2019"
step1["_evdt"] = pd.to_datetime(step1["status_effective_date"], errors="coerce")
_evmap = dict(zip(step1.loc[step1["y_event"] == 1, "frn"].astype(str),
                  step1.loc[step1["y_event"] == 1, "_evdt"]))
_is_ctrl = (cohort["role"].astype(str) == "control").values
_owner = np.where(_is_ctrl,
                  cohort["case_frn"].astype(str).str.replace(r"\.0$", "", regex=True),
                  cohort["frn"].astype(str))
_evdate = pd.Series(_owner, index=cohort.index).map(_evmap)
_CUTOFF = pd.Timestamp(f"{_CUT_YEAR}-01-01")
_train_mask = (_evdate < _CUTOFF).fillna(False).values
_test_mask = (_evdate >= _CUTOFF).fillna(False).values
print(f"\n  [TEMPORAL] corte {_CUTOFF.date()} | filas sin fecha de evento (excluidas): {int(_evdate.isna().sum())}")
X_train, X_test = X[_train_mask], X[_test_mask]
y_train, y_test = y[_train_mask], y[_test_mask]
print(f"\n  Train: {len(X_train):,} ({int(y_train.sum())} eventos, {y_train.mean():.1%})")
print(f"  Test : {len(X_test):,} ({int(y_test.sum())} eventos, {y_test.mean():.1%})")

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

# --- Resumen del ejercicio de validación temporal (no aplica CV/SHAP/priorización) ---
from sklearn.metrics import roc_auc_score, roc_curve
def _gini_ks(yt, yp):
    a = roc_auc_score(yt, yp); f, t, _ = roc_curve(yt, yp)
    return a, 2 * a - 1, float(np.max(t - f))
print(f"\n{'=' * 74}")
print(f"  VALIDACION TEMPORAL - corte {_CUTOFF.date()}  (train < corte, test >= corte)")
print(f"{'=' * 74}")
print(f"  Train: {len(y_train):,} ({int(y_train.sum())} eventos) | "
      f"Test: {len(y_test):,} ({int(y_test.sum())} eventos)")
for _nm, _yp in [("Logit", y_proba_l), ("RF", y_proba_r)]:
    _a, _g, _k = _gini_ks(y_test, _yp)
    print(f"  {_nm:6s}  AUC={_a:.3f}  Gini={_g:.3f}  KS={_k:.3f}")
