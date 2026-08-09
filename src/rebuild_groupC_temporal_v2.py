"""
rebuild_groupC_temporal_v2.py
==============================
FASE 1 v2 — corrección de leakage temporal + normalización por edad +
control de régimen PSC.

CAMBIOS RESPECTO A v1
---------------------
1) Variables stock acumuladas se normalizan a "por año":
     total_filings_atT          → filings_per_year_atT
     accounts_filings_count_atT → accounts_filings_per_year_atT
     late_filings_count_atT     → late_filings_per_year_atT
     director_total_historic_atT → directors_per_year_atT
   Razón: las firmas y=1 son evaluadas más jóvenes (mediana 4 años) que las
   y=0 (mediana 12 años); el "stock" se confunde con tiempo de exposición.

2) Variables stock de "estado" se mantienen sin normalizar:
     director_count_atT, total_officers_atT, secretary_count_atT,
     psc_count_atT, psc_top3_control_pct_atT, nationality_diversity_atT
   Razón: son fotografías del estado en T, no acumulaciones.

3) Variable de control nueva: age_at_T_years
   Edad de la firma en T_cut. Sirve como control explícito de confounder.

4) Flag de régimen PSC: psc_regime_active
   1 si T_cut >= 2016-06-30 (PSC era obligatorio), else 0.
   Permite al modelo distinguir "PSC count = 0 porque no había régimen"
   de "PSC count = 0 porque la firma no declara PSCs hoy".

OUTPUTS
-------
data/groupC_temporal_3m_v2.csv
data/groupC_temporal_6m_v2.csv
data/groupC_temporal_12m_v2.csv

USO
---
    python rebuild_groupC_temporal_v2.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

ROOT = Path(".")
DATA = ROOT / "data"
CACHE = ROOT / "cache"

INPUT_DATASET = DATA / "dataset_step1.csv"

BUFFERS = {
    "3m": 90,
    "6m": 180,
    "12m": 365,
}

T_CURRENT = pd.Timestamp("2026-04-25")
WINDOW_YEARS = 3
PSC_REGIME_DATE = pd.Timestamp("2016-06-30")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                     handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("rebuild_groupC_v2")


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def parse_date(s) -> pd.Timestamp | None:
    if not s:
        return None
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return None


def derive_officers_at_T(officers_data: dict, T_cut: pd.Timestamp) -> dict:
    items = officers_data.get("items", []) or []

    director_active = 0
    director_total_historic = 0
    total_officers = 0
    secretary_count = 0
    nationalities = set()
    director_changes = 0

    window_start = T_cut - pd.Timedelta(days=365 * WINDOW_YEARS)

    for item in items:
        appointed = parse_date(item.get("appointed_on"))
        resigned = parse_date(item.get("resigned_on"))

        if appointed is None or appointed > T_cut:
            continue

        role = (item.get("officer_role") or "").lower()
        is_director = "director" in role
        is_secretary = "secretary" in role
        is_active_at_T = (resigned is None) or (resigned > T_cut)

        total_officers += 1

        if is_director:
            director_total_historic += 1
            if is_active_at_T:
                director_active += 1

        if is_secretary and is_active_at_T:
            secretary_count += 1

        if is_active_at_T:
            nat = item.get("nationality")
            if nat:
                for n in str(nat).split(","):
                    n = n.strip().lower()
                    if n:
                        nationalities.add(n)

        if appointed >= window_start and appointed <= T_cut:
            director_changes += 1
        if resigned is not None and resigned >= window_start and resigned <= T_cut:
            director_changes += 1

    return {
        "director_count_atT": director_active,
        "director_total_historic_atT": director_total_historic,
        "total_officers_atT": total_officers,
        "secretary_count_atT": secretary_count,
        "director_changes_3y_atT": director_changes,
        "nationality_diversity_atT": len(nationalities),
    }


def derive_pscs_at_T(pscs_data: dict, T_cut: pd.Timestamp) -> dict:
    items = pscs_data.get("items", []) or []

    psc_count = 0
    control_pcts = []

    for item in items:
        kind = (item.get("kind") or "").lower()
        if "statement" in kind:
            continue

        notified = parse_date(item.get("notified_on"))
        ceased = parse_date(item.get("ceased_on"))

        if notified is None or notified > T_cut:
            continue

        if ceased is not None and ceased <= T_cut:
            continue

        psc_count += 1
        natures = item.get("natures_of_control", []) or []
        pct = _parse_control_nature(natures)
        if pct is not None:
            control_pcts.append(pct)

    control_pcts.sort(reverse=True)
    top3 = sum(control_pcts[:3]) if control_pcts else 0
    top3 = min(top3, 100.0)

    return {
        "psc_count_atT": psc_count,
        "psc_top3_control_pct_atT": round(top3, 2),
    }


def _parse_control_nature(natures: list) -> float | None:
    for n in natures:
        n = str(n).lower()
        if "75-to-100" in n:
            return 87.5
        if "50-to-75" in n:
            return 62.5
        if "25-to-50" in n:
            return 37.5
        if "less-than-25" in n or "0-to-25" in n:
            return 12.5
    return None


def derive_filings_at_T(filings_data: dict, T_cut: pd.Timestamp) -> dict:
    items = filings_data.get("items", []) or []

    total_filings = 0
    accounts_count = 0
    late_filings = 0
    last_accounts_date = None

    for item in items:
        date = parse_date(item.get("date"))
        if date is None or date > T_cut:
            continue

        total_filings += 1
        category = (item.get("category") or "").lower()
        if category == "accounts":
            accounts_count += 1
            if last_accounts_date is None or date > last_accounts_date:
                last_accounts_date = date

            descr_values = item.get("description_values", {}) or {}
            period_end = (
                descr_values.get("made_up_date")
                or descr_values.get("made_up_to")
                or item.get("action_date")
            )
            period_end_dt = parse_date(period_end) if period_end else None
            if period_end_dt and (date - period_end_dt).days > 9 * 30:
                late_filings += 1

    return {
        "total_filings_atT": total_filings,
        "accounts_filings_count_atT": accounts_count,
        "late_filings_count_atT": late_filings,
        "filing_date_last_accounts_atT": (
            last_accounts_date.strftime("%Y-%m-%d") if last_accounts_date else ""
        ),
    }


def cache_get(category: str, key: str) -> dict | None:
    p = CACHE / category / f"{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


# ==============================================================================
# 1. CARGA Y PREPARACIÓN
# ==============================================================================

section("1. CARGA Y PREPARACIÓN")

print(f"\n[1.1] Leyendo {INPUT_DATASET}...")
df = pd.read_csv(INPUT_DATASET, low_memory=False)
matched = df[df["matched"] == True].copy()
print(f"      Matched: {len(matched):,}")

matched["status_dt"] = pd.to_datetime(matched["status_effective_date"], errors="coerce")
matched["incorporation_dt"] = pd.to_datetime(matched["ch_incorporation_date"], errors="coerce")
print(f"      Con status_dt válido       : {matched['status_dt'].notna().sum():,}")
print(f"      Con incorporation_dt válido: {matched['incorporation_dt'].notna().sum():,}")


# ==============================================================================
# 2. CALCULAR T_CUT POR BUFFER + AGE + PSC FLAG
# ==============================================================================

section("2. CALCULAR T_CUT, AGE Y FLAGS")

for buf_name, buf_days in BUFFERS.items():
    col_T = f"T_cut_{buf_name}"
    matched[col_T] = T_CURRENT
    mask_y1 = matched["y_event"] == 1
    matched.loc[mask_y1, col_T] = matched.loc[mask_y1, "status_dt"] - pd.Timedelta(days=buf_days)

    # Age at T_cut (años entre incorporation y T_cut)
    col_age = f"age_at_T_{buf_name}"
    matched[col_age] = (matched[col_T] - matched["incorporation_dt"]).dt.days / 365.25
    # Sanitizar: edades negativas o NaN → 0
    matched.loc[matched[col_age] < 0, col_age] = 0
    matched[col_age] = matched[col_age].fillna(0)

    # Flag de régimen PSC: 1 si T_cut >= 30 junio 2016
    col_psc_flag = f"psc_regime_active_{buf_name}"
    matched[col_psc_flag] = (matched[col_T] >= PSC_REGIME_DATE).astype(int)

    print(f"\n  Buffer {buf_name}:")
    print(f"    Age (años) en T_cut:")
    for ye in [0, 1]:
        sub = matched[matched["y_event"] == ye]
        print(f"      y={ye}: median {sub[col_age].median():.1f}, q25 {sub[col_age].quantile(0.25):.1f}, q75 {sub[col_age].quantile(0.75):.1f}")
    print(f"    PSC régimen activo (T_cut >= 2016-06-30):")
    for ye in [0, 1]:
        sub = matched[matched["y_event"] == ye]
        pct = sub[col_psc_flag].mean()
        print(f"      y={ye}: {pct:.1%} con régimen activo")


# ==============================================================================
# 3. RECONSTRUCCIÓN POR BUFFER
# ==============================================================================

section("3. RECONSTRUCCIÓN DE VARIABLES POR BUFFER")


def rebuild_for_buffer(buf_name: str) -> pd.DataFrame:
    T_cut_col = f"T_cut_{buf_name}"
    age_col = f"age_at_T_{buf_name}"
    psc_flag_col = f"psc_regime_active_{buf_name}"

    print(f"\n  Procesando buffer {buf_name}...")
    rows = []
    skipped = 0

    for _, row in tqdm(matched.iterrows(), total=len(matched), desc=f"buf={buf_name}"):
        frn = row["frn"]
        cn = str(row["ch_company_number"]).strip()
        if not cn or cn in ("nan", "None"):
            skipped += 1
            continue
        if cn.isdigit() and len(cn) < 8:
            cn = cn.zfill(8)

        T_cut = row[T_cut_col]
        if pd.isna(T_cut):
            skipped += 1
            continue

        off_data = cache_get("ch_officers", cn) or {}
        psc_data = cache_get("ch_pscs", cn) or {}
        fil_data = cache_get("ch_filings", cn) or {}

        off_features = derive_officers_at_T(off_data, T_cut)
        psc_features = derive_pscs_at_T(psc_data, T_cut)
        fil_features = derive_filings_at_T(fil_data, T_cut)

        # Variables de contexto
        age = row[age_col]
        psc_regime = row[psc_flag_col]

        row_out = {
            "frn": frn,
            "ch_company_number": cn,
            f"T_cut_{buf_name}": T_cut,
            f"age_at_T_{buf_name}": age,
            f"psc_regime_active_{buf_name}": psc_regime,
        }
        row_out.update(off_features)
        row_out.update(psc_features)
        row_out.update(fil_features)

        # === NORMALIZACIÓN POR EDAD ===
        # Para variables stock acumulado, dividir por age (clipeado para evitar /0)
        age_safe = max(age, 0.25)  # mínimo 3 meses para evitar inflación

        row_out["directors_per_year_atT"] = off_features["director_total_historic_atT"] / age_safe
        row_out["filings_per_year_atT"] = fil_features["total_filings_atT"] / age_safe
        row_out["accounts_filings_per_year_atT"] = fil_features["accounts_filings_count_atT"] / age_safe
        row_out["late_filings_per_year_atT"] = fil_features["late_filings_count_atT"] / age_safe

        rows.append(row_out)

    out_df = pd.DataFrame(rows)
    print(f"    Procesadas: {len(out_df):,}")
    if skipped:
        print(f"    Skipped: {skipped}")
    return out_df


outputs = {}
for buf_name in BUFFERS:
    df_out = rebuild_for_buffer(buf_name)
    outputs[buf_name] = df_out
    out_path = DATA / f"groupC_temporal_{buf_name}_v2.csv"
    df_out.to_csv(out_path, index=False)
    print(f"    → {out_path}")


# ==============================================================================
# 4. CHEQUEO DE LEAKAGE POST-NORMALIZACIÓN
# ==============================================================================

section("4. CHEQUEO DE LEAKAGE POST-NORMALIZACIÓN (buffer 6m)")

df_check = matched[["frn", "y_event", "status_group"]].merge(
    outputs["6m"], on="frn", how="left"
)

# Variables STOCK (estado) — esperamos ratios sin grandes cambios
print(f"\n>>> Variables STOCK (estado a T_cut) <<<")
print(f"{'Variable':<35} {'y=0 med':>12} {'y=1 med':>12} {'ratio':>10}")
print("-" * 70)
stock_vars = [
    "director_count_atT", "total_officers_atT", "secretary_count_atT",
    "nationality_diversity_atT", "psc_count_atT", "psc_top3_control_pct_atT",
    "director_changes_3y_atT",
]
for v in stock_vars:
    if v not in df_check.columns:
        continue
    m0 = df_check[df_check["y_event"] == 0][v].median()
    m1 = df_check[df_check["y_event"] == 1][v].median()
    ratio = (m1 / m0) if abs(m0) > 1e-9 else float('nan')
    print(f"{v:<35} {m0:>12.3f} {m1:>12.3f} {ratio:>10.3f}")

# Variables NORMALIZADAS — el ratio debería estar cerca de 1.0 si el confounder
# de edad era el problema, o lejos si hay señal real
print(f"\n>>> Variables NORMALIZADAS por edad <<<")
print(f"{'Variable':<35} {'y=0 med':>12} {'y=1 med':>12} {'ratio':>10}")
print("-" * 70)
ratio_vars = [
    "directors_per_year_atT",
    "filings_per_year_atT",
    "accounts_filings_per_year_atT",
    "late_filings_per_year_atT",
]
for v in ratio_vars:
    if v not in df_check.columns:
        continue
    m0 = df_check[df_check["y_event"] == 0][v].median()
    m1 = df_check[df_check["y_event"] == 1][v].median()
    ratio = (m1 / m0) if abs(m0) > 1e-9 else float('nan')
    print(f"{v:<35} {m0:>12.3f} {m1:>12.3f} {ratio:>10.3f}")

# Variables CONTROL
print(f"\n>>> Variables de CONTROL <<<")
print(f"{'Variable':<35} {'y=0 med':>12} {'y=1 med':>12}")
print("-" * 60)
for v in ["age_at_T_6m", "psc_regime_active_6m"]:
    if v not in df_check.columns:
        continue
    m0 = df_check[df_check["y_event"] == 0][v].median()
    m1 = df_check[df_check["y_event"] == 1][v].median()
    print(f"{v:<35} {m0:>12.3f} {m1:>12.3f}")

print(f"\n  INTERPRETACIÓN:")
print(f"  - Variables stock con ratio cercano a 1.0 → leakage post-evento resuelto")
print(f"  - Variables normalizadas con ratio cercano a 1.0 → confounder de edad resuelto")
print(f"  - Si los ratios siguen muy alejados de 1.0 → hay señal REAL pre-evento")


# ==============================================================================
# 5. RESUMEN
# ==============================================================================

section("FASE 1 v2 COMPLETADA")

print(f"""
Outputs (3 buffers, cada uno con normalización por edad + flag PSC):
  ✓ data/groupC_temporal_3m_v2.csv  ({len(outputs['3m']):,} firmas)
  ✓ data/groupC_temporal_6m_v2.csv  ({len(outputs['6m']):,} firmas)
  ✓ data/groupC_temporal_12m_v2.csv ({len(outputs['12m']):,} firmas)

Variables disponibles (con sufijo _atT):
  STOCK   : director_count, total_officers, secretary_count, nationality_diversity,
            psc_count, psc_top3_control_pct, director_changes_3y
  RATIO   : directors_per_year, filings_per_year, accounts_filings_per_year,
            late_filings_per_year
  CONTROL : age_at_T_{{3m,6m,12m}}, psc_regime_active_{{3m,6m,12m}}

Próximo paso: Fase 2 - reconstruir variables financieras (iXBRL) con T_cut.
""")
