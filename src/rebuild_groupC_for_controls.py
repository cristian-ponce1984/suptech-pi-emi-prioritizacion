"""
rebuild_groupC_for_controls.py
================================
SCRIPT 2 de la fase MATCHED.

Reconstruye las variables del Grupo C para los CONTROLES de la cohorte matched
usando su T_cut_artificial (la edad equivalente al caso pareado).

Aprovecha el caché de Companies House — sin llamadas API.

INSUMOS
-------
data/matched_pairs.csv  (de build_matched_cohort.py)
cache/ch_officers/, cache/ch_pscs/, cache/ch_filings/ (caché local)
data/dataset_step1.csv  (para ch_company_number por frn)

OUTPUTS
-------
data/groupC_matched_controls.csv  - variables reconstruidas para controles
data/groupC_matched_cases.csv     - variables originales de los casos (copia)

USO
---
    python rebuild_groupC_for_controls.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(".")
DATA = ROOT / "data"
CACHE = ROOT / "cache"

IN_MATCHES = DATA / "matched_pairs.csv"
IN_STEP1 = DATA / "dataset_step1.csv"
IN_GROUPC_6M = DATA / "groupC_temporal_6m_v2.csv"  # para reusar casos

OUT_CONTROLS = DATA / "groupC_matched_controls.csv"
OUT_CASES = DATA / "groupC_matched_cases.csv"

WINDOW_YEARS = 3
PSC_REGIME_DATE = pd.Timestamp("2016-06-30")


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
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {IN_MATCHES}...")
matches = pd.read_csv(IN_MATCHES, low_memory=False)
matches["case_frn"] = matches["case_frn"].astype(str).str.strip()
matches["control_frn"] = matches["control_frn"].astype(str).str.strip()
matches["control_T_cut_artificial"] = pd.to_datetime(
    matches["control_T_cut_artificial"], errors="coerce"
)
matches["case_T_cut"] = pd.to_datetime(matches["case_T_cut"], errors="coerce")
print(f"      {len(matches):,} pares caso-control")

print(f"\n[1.2] Leyendo {IN_STEP1}...")
df_base = pd.read_csv(IN_STEP1, low_memory=False)
df_base["frn"] = df_base["frn"].astype(str).str.strip()
frn_to_cn = df_base.set_index("frn")["ch_company_number"].to_dict()
print(f"      Mapeo frn → ch_company_number: {len(frn_to_cn):,}")


# ==============================================================================
# 2. RECONSTRUIR VARIABLES PARA CONTROLES
# ==============================================================================

section("2. RECONSTRUIR CONTROLES")

# Una fila por (control_frn, T_cut_artificial) único
control_keys = matches[["control_frn", "control_T_cut_artificial", "case_frn",
                          "case_psc_active"]].drop_duplicates(
    subset=["control_frn", "control_T_cut_artificial"]
).copy()
print(f"\n  Tuplas únicas (control, T_cut_artificial): {len(control_keys):,}")
print(f"  Controles únicos: {control_keys['control_frn'].nunique():,}")
print(f"  Reuso por control (mean): {len(control_keys) / control_keys['control_frn'].nunique():.2f}")

rows = []
skipped = 0
for _, row in tqdm(control_keys.iterrows(), total=len(control_keys), desc="Controles"):
    frn = row["control_frn"]
    T_cut = row["control_T_cut_artificial"]

    if pd.isna(T_cut):
        skipped += 1
        continue

    cn = frn_to_cn.get(frn)
    if not cn or pd.isna(cn):
        skipped += 1
        continue
    cn = str(cn).strip()
    if cn.isdigit() and len(cn) < 8:
        cn = cn.zfill(8)

    off_data = cache_get("ch_officers", cn) or {}
    psc_data = cache_get("ch_pscs", cn) or {}
    fil_data = cache_get("ch_filings", cn) or {}

    off_features = derive_officers_at_T(off_data, T_cut)
    psc_features = derive_pscs_at_T(psc_data, T_cut)
    fil_features = derive_filings_at_T(fil_data, T_cut)

    # age_at_T artificial
    inc_date = parse_date(off_data.get("registered_office_address", {}).get("date_of_creation"))
    # mejor: tomar incorporation desde df_base
    inc_date_from_base = pd.to_datetime(
        df_base.loc[df_base["frn"] == frn, "ch_incorporation_date"].iloc[0],
        errors="coerce"
    ) if (df_base["frn"] == frn).any() else None
    inc_date = inc_date_from_base if inc_date_from_base is not None else inc_date

    if inc_date is not None and not pd.isna(inc_date):
        age = (T_cut - inc_date).days / 365.25
    else:
        age = np.nan

    psc_regime_active = int(T_cut >= PSC_REGIME_DATE)

    row_out = {
        "frn": frn,
        "case_frn": row["case_frn"],
        "T_cut_artificial": T_cut,
        "ch_company_number": cn,
        "age_at_T_matched": age,
        "psc_regime_active_matched": psc_regime_active,
    }
    row_out.update(off_features)
    row_out.update(psc_features)
    row_out.update(fil_features)

    # Normalizaciones por edad
    age_safe = max(age if not pd.isna(age) else 0.25, 0.25)
    row_out["directors_per_year_atT"] = off_features["director_total_historic_atT"] / age_safe
    row_out["filings_per_year_atT"] = fil_features["total_filings_atT"] / age_safe
    row_out["accounts_filings_per_year_atT"] = fil_features["accounts_filings_count_atT"] / age_safe
    row_out["late_filings_per_year_atT"] = fil_features["late_filings_count_atT"] / age_safe

    rows.append(row_out)

controls_df = pd.DataFrame(rows)
print(f"\n  Reconstruidas: {len(controls_df):,}")
if skipped:
    print(f"  Skipped: {skipped}")


# ==============================================================================
# 3. CARGAR CASOS (variables ya correctas)
# ==============================================================================

section("3. CARGAR CASOS")

print(f"\n[3.1] Leyendo {IN_GROUPC_6M}...")
gc6 = pd.read_csv(IN_GROUPC_6M, low_memory=False)
gc6["frn"] = gc6["frn"].astype(str).str.strip()

case_frns = set(matches["case_frn"].unique())
cases_gc = gc6[gc6["frn"].isin(case_frns)].copy()
# Renombrar para consistencia
cases_gc = cases_gc.rename(columns={
    "age_at_T_6m": "age_at_T_matched",
    "psc_regime_active_6m": "psc_regime_active_matched",
    "T_cut_6m": "T_cut_artificial",  # mismo concepto: T_cut usado
})

print(f"      Casos a exportar: {len(cases_gc):,}")


# ==============================================================================
# 4. VERIFICACIÓN DE BALANCE
# ==============================================================================

section("4. VERIFICACIÓN DE BALANCE")

print(f"\n  Edad media (años):")
print(f"    Casos    : {cases_gc['age_at_T_matched'].mean():.2f} (median {cases_gc['age_at_T_matched'].median():.2f})")
print(f"    Controles: {controls_df['age_at_T_matched'].mean():.2f} (median {controls_df['age_at_T_matched'].median():.2f})")

print(f"\n  PSC regime activo:")
print(f"    Casos    : {cases_gc['psc_regime_active_matched'].mean():.1%}")
print(f"    Controles: {controls_df['psc_regime_active_matched'].mean():.1%}")

print(f"\n  Comparación de algunas variables (mediana):")
print(f"  {'Variable':<35} {'Casos':>10} {'Controles':>10}")
print("-" * 60)
for v in ["director_count_atT", "total_officers_atT", "psc_count_atT",
          "filings_per_year_atT", "accounts_filings_per_year_atT",
          "late_filings_per_year_atT", "directors_per_year_atT"]:
    if v in cases_gc.columns and v in controls_df.columns:
        c_med = cases_gc[v].median()
        x_med = controls_df[v].median()
        print(f"  {v:<35} {c_med:>10.3f} {x_med:>10.3f}")


# ==============================================================================
# 5. EXPORTACIÓN
# ==============================================================================

section("5. EXPORTACIÓN")

cases_gc.to_csv(OUT_CASES, index=False)
controls_df.to_csv(OUT_CONTROLS, index=False)
print(f"\n  → {OUT_CASES} ({len(cases_gc):,} filas)")
print(f"  → {OUT_CONTROLS} ({len(controls_df):,} filas)")


print(f"""

==========================================================================
  SCRIPT 2 COMPLETADO
==========================================================================

Próximo paso: ejecutar build_matched_model.py para entrenar modelo final
sobre la cohorte matched (casos + controles balanceados).
""")
