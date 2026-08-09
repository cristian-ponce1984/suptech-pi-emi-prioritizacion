"""
temporal_features_analysis.py
==============================
Construye 5 variables temporales adicionales para la cohorte matched y aplica
criterio de preregistro para decidir cuáles entran al modelo final.

VARIABLES
---------
1. officer_changes_last_12m_pre_T
2. psc_changes_last_12m_pre_T
3. months_since_last_accounts_atT
4. gap_filings_last_2y_atT
5. consecutive_late_filings_last_2y_atT

CRITERIO DE PREREGISTRO (ANTES de ver resultados)
-------------------------------------------------
Una variable entra al modelo si:
  - median_ratio (caso/control) fuera de [0.8, 1.2], O
  - |r de Pearson con y_event| >= 0.10

INSUMOS
-------
data/matched_pairs.csv
data/groupC_matched_cases.csv      (para tener T_cut por caso)
data/groupC_matched_controls.csv   (para tener T_cut_artificial por control)
data/dataset_step1.csv             (para mapeo frn → ch_company_number)
cache/ch_officers/, ch_pscs/, ch_filings/ (caché local)

OUTPUTS
-------
data/temporal_features.csv         - 5 variables por firma de la cohorte
data/temporal_features_report.txt  - análisis + decisión por variable
data/temporal_features_keep.txt    - listado de variables que pasan

USO
---
    python temporal_features_analysis.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(".")
DATA = ROOT / "data"
CACHE = ROOT / "cache"

IN_MATCHES = DATA / "matched_pairs.csv"
IN_CASES = DATA / "groupC_matched_cases.csv"
IN_CONTROLS = DATA / "groupC_matched_controls.csv"
IN_STEP1 = DATA / "dataset_step1.csv"

OUT_FEATURES = DATA / "temporal_features.csv"
OUT_REPORT = DATA / "temporal_features_report.txt"
OUT_KEEP = DATA / "temporal_features_keep.txt"

# Ventanas
WINDOW_12M = 365
WINDOW_24M = 730

# Criterio preregistro
RATIO_LOW = 0.8
RATIO_HIGH = 1.2
ABS_R_MIN = 0.10


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def parse_date(s):
    if not s:
        return None
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return None


def cache_get(category: str, key: str) -> dict | None:
    p = CACHE / category / f"{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# ==============================================================================
# DERIVACIÓN POR FIRMA
# ==============================================================================

def derive_temporal_features(frn: str, cn: str, T_cut: pd.Timestamp,
                                psc_regime_active: int) -> dict:
    """Construye las 5 variables temporales para una firma con T_cut dado."""
    out = {
        "officer_changes_last_12m_pre_T": 0,
        "psc_changes_last_12m_pre_T": np.nan if psc_regime_active == 0 else 0,
        "months_since_last_accounts_atT": np.nan,
        "no_accounts_history": 1,  # se actualiza si encuentra alguno
        "gap_filings_last_2y_atT": np.nan,
        "consecutive_late_filings_last_2y_atT": 0,
    }

    if not cn or pd.isna(T_cut):
        return out

    # --- OFFICERS ---
    off_data = cache_get("ch_officers", cn) or {}
    items = off_data.get("items", []) or []
    win_start_12m = T_cut - pd.Timedelta(days=WINDOW_12M)

    officer_changes = 0
    for item in items:
        appointed = parse_date(item.get("appointed_on"))
        resigned = parse_date(item.get("resigned_on"))
        # Solo contamos eventos en la ventana 12m PRE-T (no después de T)
        if appointed is not None and win_start_12m <= appointed <= T_cut:
            officer_changes += 1
        if resigned is not None and win_start_12m <= resigned <= T_cut:
            officer_changes += 1
    out["officer_changes_last_12m_pre_T"] = officer_changes

    # --- PSCs (solo si régimen activo) ---
    if psc_regime_active == 1:
        psc_data = cache_get("ch_pscs", cn) or {}
        psc_items = psc_data.get("items", []) or []
        psc_changes = 0
        for item in psc_items:
            kind = (item.get("kind") or "").lower()
            if "statement" in kind:
                continue
            notified = parse_date(item.get("notified_on"))
            ceased = parse_date(item.get("ceased_on"))
            if notified is not None and win_start_12m <= notified <= T_cut:
                psc_changes += 1
            if ceased is not None and win_start_12m <= ceased <= T_cut:
                psc_changes += 1
        out["psc_changes_last_12m_pre_T"] = psc_changes

    # --- FILINGS ---
    fil_data = cache_get("ch_filings", cn) or {}
    fil_items = fil_data.get("items", []) or []

    accounts_dates = []  # accounts filings pre-T
    accounts_late_flags = []  # paralelo a accounts_dates
    all_filings_pre_T = []  # cualquier filing pre-T en últimos 2 años

    win_start_24m = T_cut - pd.Timedelta(days=WINDOW_24M)

    for item in fil_items:
        date = parse_date(item.get("date"))
        if date is None or date > T_cut:
            continue

        # Todos los filings en ventana 24m
        if win_start_24m <= date <= T_cut:
            all_filings_pre_T.append(date)

        # Accounts filings (todos pre-T)
        category = (item.get("category") or "").lower()
        if category == "accounts":
            descr_values = item.get("description_values", {}) or {}
            period_end = (
                descr_values.get("made_up_date")
                or descr_values.get("made_up_to")
                or item.get("action_date")
            )
            period_end_dt = parse_date(period_end) if period_end else None
            is_late = (period_end_dt is not None and
                        (date - period_end_dt).days > 9 * 30)

            accounts_dates.append(date)
            accounts_late_flags.append(is_late)

    # months_since_last_accounts: máximo accounts_date < T_cut
    if accounts_dates:
        out["no_accounts_history"] = 0
        last_accounts = max(accounts_dates)
        out["months_since_last_accounts_atT"] = (T_cut - last_accounts).days / 30.44

    # gap_filings_last_2y: máximo gap entre filings consecutivos en ventana 24m
    if len(all_filings_pre_T) >= 2:
        sorted_dates = sorted(all_filings_pre_T)
        gaps = [(sorted_dates[i+1] - sorted_dates[i]).days for i in range(len(sorted_dates) - 1)]
        out["gap_filings_last_2y_atT"] = max(gaps)

    # consecutive_late_filings: racha máxima de late filings en últimos 2 años
    # tomar accounts filings en ventana 24m, ordenados, calcular racha
    accounts_in_24m = [
        (d, late) for d, late in zip(accounts_dates, accounts_late_flags)
        if d >= win_start_24m
    ]
    accounts_in_24m.sort(key=lambda x: x[0])

    max_streak = 0
    current = 0
    for _, is_late in accounts_in_24m:
        if is_late:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    out["consecutive_late_filings_last_2y_atT"] = max_streak

    return out


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {IN_CASES}...")
cases_gc = pd.read_csv(IN_CASES, low_memory=False)
cases_gc["frn"] = cases_gc["frn"].astype(str).str.strip()
cases_gc["T_cut_artificial"] = pd.to_datetime(cases_gc["T_cut_artificial"], errors="coerce")
print(f"      Casos: {len(cases_gc):,}")

print(f"\n[1.2] Leyendo {IN_CONTROLS}...")
controls_gc = pd.read_csv(IN_CONTROLS, low_memory=False)
controls_gc["frn"] = controls_gc["frn"].astype(str).str.strip()
controls_gc["T_cut_artificial"] = pd.to_datetime(controls_gc["T_cut_artificial"], errors="coerce")
print(f"      Controles: {len(controls_gc):,}")

print(f"\n[1.3] Leyendo {IN_STEP1}...")
df_base = pd.read_csv(IN_STEP1, low_memory=False)
df_base["frn"] = df_base["frn"].astype(str).str.strip()
frn_to_cn = df_base.set_index("frn")["ch_company_number"].to_dict()


# ==============================================================================
# 2. CONSTRUIR VARIABLES TEMPORALES
# ==============================================================================

section("2. CONSTRUIR VARIABLES TEMPORALES")


def process_group(df_group: pd.DataFrame, label: str) -> pd.DataFrame:
    print(f"\n  Procesando {label}: {len(df_group):,} firmas...")
    rows = []
    for _, row in tqdm(df_group.iterrows(), total=len(df_group), desc=label):
        frn = row["frn"]
        T_cut = row["T_cut_artificial"]
        psc_regime = int(row["psc_regime_active_matched"])

        cn = frn_to_cn.get(frn)
        if not cn or pd.isna(cn):
            cn = ""
        cn = str(cn).strip()
        if cn.isdigit() and len(cn) < 8:
            cn = cn.zfill(8)

        features = derive_temporal_features(frn, cn, T_cut, psc_regime)
        features["frn"] = frn
        features["T_cut_artificial"] = T_cut
        features["role"] = label.lower()
        rows.append(features)

    return pd.DataFrame(rows)


cases_temp = process_group(cases_gc, "Casos")
controls_temp = process_group(controls_gc, "Controles")

# Concatenar
all_temp = pd.concat([cases_temp, controls_temp], ignore_index=True)
print(f"\n  Total tuplas: {len(all_temp):,}")

# Asignar y_event
all_temp["y_event"] = (all_temp["role"] == "casos").astype(int)


# ==============================================================================
# 3. ANÁLISIS COMPARATIVO Y CRITERIO DE PREREGISTRO
# ==============================================================================

section("3. ANÁLISIS POR VARIABLE")

variables_to_analyze = [
    "officer_changes_last_12m_pre_T",
    "psc_changes_last_12m_pre_T",
    "months_since_last_accounts_atT",
    "gap_filings_last_2y_atT",
    "consecutive_late_filings_last_2y_atT",
]

results = []
report_lines = []
report_lines.append("=" * 70)
report_lines.append("ANÁLISIS DE VARIABLES TEMPORALES — Cohorte matched")
report_lines.append("=" * 70)
report_lines.append("")
report_lines.append(f"Criterio de preregistro:")
report_lines.append(f"  - median_ratio (caso/control) fuera de [{RATIO_LOW}, {RATIO_HIGH}], O")
report_lines.append(f"  - |r de Pearson con y_event| >= {ABS_R_MIN}")
report_lines.append("")
report_lines.append(f"Tamaños: casos={len(cases_temp):,}, controles={len(controls_temp):,}")
report_lines.append("")

for v in variables_to_analyze:
    if v not in all_temp.columns:
        continue

    case_vals = cases_temp[v].dropna()
    ctrl_vals = controls_temp[v].dropna()

    case_med = case_vals.median() if len(case_vals) > 0 else np.nan
    ctrl_med = ctrl_vals.median() if len(ctrl_vals) > 0 else np.nan
    case_mean = case_vals.mean() if len(case_vals) > 0 else np.nan
    ctrl_mean = ctrl_vals.mean() if len(ctrl_vals) > 0 else np.nan

    ratio = (case_med / ctrl_med) if (ctrl_med is not None and abs(ctrl_med) > 1e-9) else float('nan')

    # Correlación con y_event (en toda la cohorte)
    valid = all_temp[[v, "y_event"]].dropna()
    if len(valid) > 30:
        r = valid.corr().iloc[0, 1]
    else:
        r = np.nan

    # Aplicar criterio
    pass_ratio = (not np.isnan(ratio)) and (ratio < RATIO_LOW or ratio > RATIO_HIGH)
    pass_r = (not np.isnan(r)) and (abs(r) >= ABS_R_MIN)
    keeps = pass_ratio or pass_r

    n_missing_cases = cases_temp[v].isna().sum()
    n_missing_ctrls = controls_temp[v].isna().sum()

    print(f"\n  >>> {v} <<<")
    print(f"    Casos    : n={len(case_vals):>5} (NaN={n_missing_cases:>5}) median={case_med:>8.3f} mean={case_mean:>8.3f}")
    print(f"    Controles: n={len(ctrl_vals):>5} (NaN={n_missing_ctrls:>5}) median={ctrl_med:>8.3f} mean={ctrl_mean:>8.3f}")
    print(f"    Median ratio (caso/control): {ratio:.3f}")
    print(f"    r de Pearson con y_event   : {r:+.3f}")
    print(f"    Pasa criterio (ratio): {pass_ratio}")
    print(f"    Pasa criterio (|r|)  : {pass_r}")
    print(f"    DECISIÓN: {'INCLUIR' if keeps else 'EXCLUIR'}")

    report_lines.append(f"--- {v} ---")
    report_lines.append(f"  Casos    : n={len(case_vals)}, NaN={n_missing_cases}, median={case_med:.3f}, mean={case_mean:.3f}")
    report_lines.append(f"  Controles: n={len(ctrl_vals)}, NaN={n_missing_ctrls}, median={ctrl_med:.3f}, mean={ctrl_mean:.3f}")
    report_lines.append(f"  Median ratio (caso/control): {ratio:.3f}")
    report_lines.append(f"  r de Pearson con y_event   : {r:+.3f}")
    report_lines.append(f"  Pasa ratio: {pass_ratio} | Pasa r: {pass_r}")
    report_lines.append(f"  DECISIÓN: {'INCLUIR' if keeps else 'EXCLUIR'}")
    report_lines.append("")

    results.append({
        "variable": v,
        "n_cases": len(case_vals),
        "n_controls": len(ctrl_vals),
        "median_case": case_med,
        "median_control": ctrl_med,
        "median_ratio": ratio,
        "pearson_r": r,
        "pass_ratio": pass_ratio,
        "pass_r": pass_r,
        "keep": keeps,
    })

results_df = pd.DataFrame(results)


# ==============================================================================
# 4. EXPORTACIÓN
# ==============================================================================

section("4. EXPORTACIÓN")

# Features completas
all_temp.to_csv(OUT_FEATURES, index=False)
print(f"\n  → {OUT_FEATURES} ({len(all_temp):,} filas)")

# Reporte detallado
keep_vars = results_df[results_df["keep"]]["variable"].tolist()
discard_vars = results_df[~results_df["keep"]]["variable"].tolist()

report_lines.append("=" * 70)
report_lines.append("RESUMEN FINAL")
report_lines.append("=" * 70)
report_lines.append(f"\nVariables que PASAN al modelo ({len(keep_vars)}):")
for v in keep_vars:
    report_lines.append(f"  ✓ {v}")
report_lines.append(f"\nVariables DESCARTADAS ({len(discard_vars)}):")
for v in discard_vars:
    report_lines.append(f"  ✗ {v}")

with open(OUT_REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print(f"  → {OUT_REPORT}")

# Lista de variables que pasan
with open(OUT_KEEP, "w", encoding="utf-8") as f:
    for v in keep_vars:
        f.write(v + "\n")
print(f"  → {OUT_KEEP}")


# ==============================================================================
# 5. RESUMEN
# ==============================================================================

section("RESUMEN")

print(f"""
  Variables construidas    : {len(variables_to_analyze)}
  Variables que PASAN      : {len(keep_vars)}
  Variables DESCARTADAS    : {len(discard_vars)}

  Variables INCLUIR en modelo final:""")
for v in keep_vars:
    row = results_df[results_df["variable"] == v].iloc[0]
    print(f"    ✓ {v}")
    print(f"        median ratio = {row['median_ratio']:.3f}, r = {row['pearson_r']:+.3f}")

print(f"""
  Variables DESCARTADAS (no cumplieron criterio de preregistro):""")
for v in discard_vars:
    row = results_df[results_df["variable"] == v].iloc[0]
    print(f"    ✗ {v}")
    print(f"        median ratio = {row['median_ratio']:.3f}, r = {row['pearson_r']:+.3f}")

print(f"""
Próximo paso:
  Si hay variables que pasan → script de modelo final con estas variables añadidas
  Si NO hay variables que pasan → cerrar modelado y avanzar a redacción
""")
