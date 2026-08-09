"""
rebuild_groupC_temporal.py
===========================
FASE 1 de la corrección de leakage temporal.

Reconstruye las variables del Grupo C (officers, PSCs, filings) usando un
snapshot temporal: para cada firma, solo se considera información disponible
ANTES de una fecha de corte T_cut.

DISEÑO
------
T_cut por firma según buffer:
  - y=0 (active)     : T_cut = 2026-04-25 (fecha actual)
  - y=1 (cancelled/revoked): T_cut = status_effective_date - buffer_days

3 buffers calculados en paralelo: 90, 180, 365 días.

Variables reconstruidas (sufijo _atT):
  - director_count_atT       (directores ACTIVOS en T_cut)
  - director_total_historic_atT
  - total_officers_atT
  - secretary_count_atT
  - director_changes_3y_atT  (cambios en [T-3y, T])
  - nationality_diversity_atT
  - psc_count_atT
  - psc_top3_control_pct_atT
  - total_filings_atT        (filings antes de T_cut)
  - accounts_filings_count_atT
  - late_filings_count_atT
  - filing_date_last_accounts_atT

OUTPUTS
-------
data/groupC_temporal_3m.csv
data/groupC_temporal_6m.csv
data/groupC_temporal_12m.csv

USO
---
    python rebuild_groupC_temporal.py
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

CACHE_OFFICERS = CACHE / "ch_officers"
CACHE_PSCS = CACHE / "ch_pscs"
CACHE_FILINGS = CACHE / "ch_filings"

INPUT_DATASET = DATA / "dataset_step1.csv"

# Buffers a calcular (en días)
BUFFERS = {
    "3m": 90,
    "6m": 180,
    "12m": 365,
}

# Fecha "actual" para firmas y=0
T_CURRENT = pd.Timestamp("2026-04-25")

# Ventana para director_changes
WINDOW_YEARS = 3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                     handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("rebuild_groupC")


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# FUNCIONES DE DERIVACIÓN TEMPORAL
# ==============================================================================

def parse_date(s) -> pd.Timestamp | None:
    if not s:
        return None
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return None


def derive_officers_at_T(officers_data: dict, T_cut: pd.Timestamp) -> dict:
    """
    Officers que estaban activos en T_cut.
    Un officer está activo si: appointed_on <= T_cut AND (resigned_on is None OR resigned_on > T_cut).
    """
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

        # Verificar si el officer existía en T_cut
        if appointed is None or appointed > T_cut:
            # El officer ni siquiera estaba nombrado en T_cut → ignorar
            continue

        # Officer estaba nombrado a T_cut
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

        # Nationality solo de activos en T
        if is_active_at_T:
            nat = item.get("nationality")
            if nat:
                for n in str(nat).split(","):
                    n = n.strip().lower()
                    if n:
                        nationalities.add(n)

        # Cambios en la ventana [T-3y, T]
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
    """
    PSCs activos en T_cut.
    Activo si: notified_on <= T_cut AND (ceased_on is None OR ceased_on > T_cut).
    """
    items = pscs_data.get("items", []) or []

    psc_count = 0
    control_pcts = []

    for item in items:
        kind = (item.get("kind") or "").lower()
        if "statement" in kind:
            continue

        notified = parse_date(item.get("notified_on"))
        ceased = parse_date(item.get("ceased_on"))

        # Si no hay notified_on, no podemos saber si existía a T_cut; lo excluimos
        if notified is None or notified > T_cut:
            continue

        # Cesado antes de T_cut? Entonces ya no estaba activo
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
    """
    Filings presentados ANTES de T_cut.
    """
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

            # Detección de filing tardío (mismo algoritmo que antes)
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
print(f"      {len(df):,} filas")

matched = df[df["matched"] == True].copy()
print(f"      Matched: {len(matched):,}")

# Parsear status_effective_date
matched["status_dt"] = pd.to_datetime(matched["status_effective_date"], errors="coerce")
print(f"      Con status_dt válido: {matched['status_dt'].notna().sum():,}")


# ==============================================================================
# 2. CALCULAR T_CUT PARA CADA BUFFER
# ==============================================================================

section("2. CALCULAR T_CUT POR BUFFER")

T_cut_cols = {}
for buf_name, buf_days in BUFFERS.items():
    col = f"T_cut_{buf_name}"
    matched[col] = T_CURRENT  # default para y=0
    mask_y1 = matched["y_event"] == 1
    matched.loc[mask_y1, col] = matched.loc[mask_y1, "status_dt"] - pd.Timedelta(days=buf_days)
    T_cut_cols[buf_name] = col

    # Estadísticas
    print(f"\n  Buffer {buf_name} ({buf_days} días):")
    print(f"    y=0: T_cut = {T_CURRENT} (fijo)")
    sub_y1 = matched[mask_y1]
    print(f"    y=1: median T_cut = {sub_y1[col].median()}")
    print(f"         min          = {sub_y1[col].min()}")
    print(f"         max          = {sub_y1[col].max()}")
    print(f"         con NaN      = {sub_y1[col].isna().sum()}")


# ==============================================================================
# 3. RECONSTRUCCIÓN POR BUFFER
# ==============================================================================

section("3. RECONSTRUCCIÓN DE VARIABLES POR BUFFER")


def rebuild_for_buffer(buf_name: str, T_cut_col: str) -> pd.DataFrame:
    """Reconstruye todas las variables Grupo C para un buffer específico."""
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

        # Cargar caché
        off_data = cache_get("ch_officers", cn) or {}
        psc_data = cache_get("ch_pscs", cn) or {}
        fil_data = cache_get("ch_filings", cn) or {}

        # Derivar variables temporales
        off_features = derive_officers_at_T(off_data, T_cut)
        psc_features = derive_pscs_at_T(psc_data, T_cut)
        fil_features = derive_filings_at_T(fil_data, T_cut)

        row_out = {"frn": frn, "ch_company_number": cn, f"T_cut_{buf_name}": T_cut}
        row_out.update(off_features)
        row_out.update(psc_features)
        row_out.update(fil_features)
        rows.append(row_out)

    out_df = pd.DataFrame(rows)
    print(f"    Procesadas: {len(out_df):,}")
    if skipped:
        print(f"    Skipped (sin T_cut o CN): {skipped}")
    return out_df


outputs = {}
for buf_name, buf_col in T_cut_cols.items():
    df_out = rebuild_for_buffer(buf_name, buf_col)
    outputs[buf_name] = df_out
    out_path = DATA / f"groupC_temporal_{buf_name}.csv"
    df_out.to_csv(out_path, index=False)
    print(f"    → {out_path}")


# ==============================================================================
# 4. RESUMEN COMPARATIVO
# ==============================================================================

section("4. RESUMEN COMPARATIVO POR BUFFER")

print(f"\n{'Variable':<35} {'3m mediana':>12} {'6m mediana':>12} {'12m mediana':>12}")
print("-" * 75)

variables_to_compare = [
    "director_count_atT",
    "director_total_historic_atT",
    "total_officers_atT",
    "secretary_count_atT",
    "director_changes_3y_atT",
    "nationality_diversity_atT",
    "psc_count_atT",
    "psc_top3_control_pct_atT",
    "total_filings_atT",
    "accounts_filings_count_atT",
    "late_filings_count_atT",
]

for v in variables_to_compare:
    medians = []
    for buf in ["3m", "6m", "12m"]:
        med = outputs[buf][v].median()
        medians.append(med)
    print(f"{v:<35} {medians[0]:>12.2f} {medians[1]:>12.2f} {medians[2]:>12.2f}")


# ==============================================================================
# 5. CHEQUEO DE LEAKAGE: comparar y=0 vs y=1 en buffer 6m
# ==============================================================================

section("5. CHEQUEO DE LEAKAGE — buffer 6m")

df_check = matched[["frn", "y_event", "status_group"]].merge(
    outputs["6m"], on="frn", how="left"
)

print(f"\n{'Variable':<35} {'y=0 med':>12} {'y=1 med':>12} {'ratio':>10}")
print("-" * 70)

for v in variables_to_compare:
    if v not in df_check.columns:
        continue
    m0 = df_check[df_check["y_event"] == 0][v].median()
    m1 = df_check[df_check["y_event"] == 1][v].median()
    ratio = (m1 / m0) if abs(m0) > 1e-9 else float('nan')
    print(f"{v:<35} {m0:>12.3f} {m1:>12.3f} {ratio:>10.3f}")

print(f"\n  Comparación con dataset actual (sin corrección):")
print(f"  Si los ratios se acercan a 1.0, indicaría que el snapshot temporal")
print(f"  redujo el sesgo. Ratios muy alejados de 1.0 indican que la firma")
print(f"  realmente era distinta antes del evento.")

print(f"\n{'=' * 74}")
print(f"  FASE 1 COMPLETADA")
print(f"{'=' * 74}")
print(f"""
Outputs:
  ✓ data/groupC_temporal_3m.csv  ({len(outputs['3m']):,} firmas)
  ✓ data/groupC_temporal_6m.csv  ({len(outputs['6m']):,} firmas)
  ✓ data/groupC_temporal_12m.csv ({len(outputs['12m']):,} firmas)

Próximo paso: Fase 2 - reconstruir variables financieras (iXBRL) con T_cut.
""")
