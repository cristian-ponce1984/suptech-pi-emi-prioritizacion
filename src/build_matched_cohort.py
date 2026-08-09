"""
build_matched_cohort.py
========================
SCRIPT 1 de la fase MATCHED (corrección de confounder estructural).

Para cada firma y=1 (caso), busca hasta k=3 controles entre firmas y=0
(active) que cumplan:
  - MATCH EXACTO: license_type, psc_regime_active (en su T_cut respectivo)
  - MATCH APROXIMADO: incorporation_date ±2 años

Para cada control matched, asigna T_cut_artificial = incorporation_date +
age_at_T_caso (la misma edad a la que se evaluó el caso).

Restricción: T_cut_artificial < HOY. Si el control no es lo suficientemente
viejo para tener la edad del caso, se descarta.

OUTPUTS
-------
data/matched_pairs.csv      - una fila por par (caso, control)
data/matched_cohort.csv     - vista única de la cohorte (caso + controles dedup)
data/matching_summary.txt   - reporte metodológico

USO
---
    python build_matched_cohort.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


DATA = Path("data")
IN_DATASET = DATA / "dataset_final_6m.csv"

# Parámetros de matching
K_CONTROLS = 3
TOLERANCE_DAYS = 365 * 2  # ±2 años
T_CURRENT = pd.Timestamp("2026-04-25")
PSC_REGIME_DATE = pd.Timestamp("2016-06-30")
RANDOM_STATE = 42


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {IN_DATASET}...")
df = pd.read_csv(IN_DATASET, low_memory=False)
print(f"      {len(df):,} firmas")
print(f"      y_event rate: {df['y_event'].mean():.1%}")

# Tipos
df["frn"] = df["frn"].astype(str).str.strip()
df["incorporation_dt"] = pd.to_datetime(df["ch_incorporation_date"], errors="coerce")
df["T_cut_6m"] = pd.to_datetime(df["T_cut_6m"], errors="coerce")

# Validez
df = df.dropna(subset=["incorporation_dt", "T_cut_6m", "license_type"])
print(f"      Tras dropna en fechas/license: {len(df):,}")


# ==============================================================================
# 2. DIVIDIR EN CASOS Y POOL DE CONTROLES
# ==============================================================================

section("2. CASOS Y POOL DE CONTROLES")

cases = df[df["y_event"] == 1].copy()
controls_pool = df[df["y_event"] == 0].copy()

print(f"\n      Casos (y=1)     : {len(cases):,}")
print(f"      Pool controles  : {len(controls_pool):,}")

# Filtrar casos con T_cut válido (positivo respecto a incorporation)
cases["days_to_event"] = (cases["T_cut_6m"] - cases["incorporation_dt"]).dt.days
cases = cases[cases["days_to_event"] > 0].copy()
print(f"      Casos con T_cut > incorporation: {len(cases):,}")
print(f"      Distribución de age_at_T_6m (casos):")
print(cases["age_at_T_6m"].describe().round(2).to_string())


# ==============================================================================
# 3. MATCHING
# ==============================================================================

section("3. MATCHING")

print(f"\n  Parámetros:")
print(f"    k controles por caso: {K_CONTROLS}")
print(f"    Tolerancia incorporación: ±{TOLERANCE_DAYS} días (~2 años)")
print(f"    Match exacto: license_type, psc_regime_active_6m")
print(f"    Restricción control: incorporation + age_caso < HOY")

# Agrupar pool por license_type para acelerar
controls_pool_grouped = {}
for lt, sub in controls_pool.groupby("license_type"):
    controls_pool_grouped[lt] = sub.reset_index(drop=True)

# Para reproducibilidad
rng = np.random.default_rng(RANDOM_STATE)

matches = []
cases_unmatched = []
cases_partial = []

for _, case in cases.iterrows():
    case_lt = case["license_type"]
    case_inc = case["incorporation_dt"]
    case_age = case["age_at_T_6m"]
    case_psc_active = case["psc_regime_active_6m"]
    case_frn = case["frn"]

    if case_lt not in controls_pool_grouped:
        cases_unmatched.append(case_frn)
        continue

    pool = controls_pool_grouped[case_lt]

    # Filtro: incorporación ±2 años
    days_diff = (pool["incorporation_dt"] - case_inc).dt.days
    mask_inc = days_diff.abs() <= TOLERANCE_DAYS

    # T_cut_artificial = incorporation_control + case_age
    candidate_T_cut = pool["incorporation_dt"] + pd.Timedelta(days=case_age * 365.25)

    # Restricción: T_cut_artificial < HOY
    mask_T = candidate_T_cut < T_CURRENT

    # Match exacto en psc_regime_active basado en T_cut_artificial
    candidate_psc_active = (candidate_T_cut >= PSC_REGIME_DATE).astype(int)
    mask_psc = candidate_psc_active == case_psc_active

    # Aplicar todos los filtros
    valid_mask = mask_inc & mask_T & mask_psc
    candidates = pool[valid_mask].copy()
    candidates["T_cut_artificial"] = candidate_T_cut[valid_mask]
    candidates["days_inc_diff"] = days_diff[valid_mask].abs()

    if len(candidates) == 0:
        cases_unmatched.append(case_frn)
        continue

    # Seleccionar k controles: priorizar los de incorporación más cercana
    candidates = candidates.sort_values("days_inc_diff")
    n_to_take = min(K_CONTROLS, len(candidates))

    if len(candidates) < K_CONTROLS:
        cases_partial.append((case_frn, len(candidates)))

    chosen = candidates.head(n_to_take)

    for _, ctrl in chosen.iterrows():
        matches.append({
            "case_frn": case_frn,
            "control_frn": ctrl["frn"],
            "license_type": case_lt,
            "case_incorporation": case_inc,
            "control_incorporation": ctrl["incorporation_dt"],
            "case_age_at_T": case_age,
            "case_T_cut": case["T_cut_6m"],
            "control_T_cut_artificial": ctrl["T_cut_artificial"],
            "case_psc_active": int(case_psc_active),
            "days_inc_diff": ctrl["days_inc_diff"],
        })

matches_df = pd.DataFrame(matches)


# ==============================================================================
# 4. RESUMEN DE MATCHING
# ==============================================================================

section("4. RESUMEN DE MATCHING")

n_cases_total = len(cases)
n_cases_matched = matches_df["case_frn"].nunique() if len(matches_df) > 0 else 0
n_cases_unmatched = len(cases_unmatched)
n_cases_partial = len(cases_partial)

print(f"\n  Casos totales              : {n_cases_total:,}")
print(f"  Casos matched (≥1 control) : {n_cases_matched:,} ({n_cases_matched/n_cases_total:.1%})")
print(f"  Casos sin match            : {n_cases_unmatched:,} ({n_cases_unmatched/n_cases_total:.1%})")
print(f"  Casos con match parcial (<k): {n_cases_partial:,}")

if len(matches_df) > 0:
    n_controls_used = matches_df["control_frn"].nunique()
    n_pairs = len(matches_df)
    pairs_per_case = matches_df.groupby("case_frn").size()
    print(f"\n  Pares totales              : {n_pairs:,}")
    print(f"  Controles únicos usados    : {n_controls_used:,}")
    print(f"  Pares por caso (media)     : {pairs_per_case.mean():.2f}")
    print(f"  Pares por caso (mediana)   : {pairs_per_case.median():.0f}")
    print(f"  Controles re-utilizados    : {n_pairs - n_controls_used:,} veces")

    print(f"\n  Distribución de days_inc_diff (entre matches):")
    print(matches_df["days_inc_diff"].describe().round(0).to_string())

    print(f"\n  Distribución por license_type:")
    print(matches_df["license_type"].value_counts().to_string())


# ==============================================================================
# 5. COHORTE FINAL (cases + controls dedup)
# ==============================================================================

section("5. COHORTE FINAL")

if len(matches_df) > 0:
    case_frns = set(matches_df["case_frn"].unique())
    # Para controles, conservar el T_cut_artificial usado (si se usa varias veces,
    # cada par tiene su T_cut; aquí necesitamos uno por control para reconstruir)
    # Decisión: cada (control, T_cut) es una fila; si un control se usa N veces
    # con N T_cut distintos, va N veces
    control_rows = matches_df[["control_frn", "control_T_cut_artificial"]].drop_duplicates()

    # Casos
    cohort_cases = cases[cases["frn"].isin(case_frns)].copy()
    cohort_cases["role"] = "case"
    cohort_cases["T_cut_to_use"] = cohort_cases["T_cut_6m"]
    cohort_cases["match_id"] = cohort_cases["frn"]  # group id = caso

    # Controles: una fila por (control_frn, T_cut_artificial)
    control_rows = control_rows.merge(
        matches_df[["case_frn", "control_frn", "control_T_cut_artificial"]],
        left_on=["control_frn", "control_T_cut_artificial"],
        right_on=["control_frn", "control_T_cut_artificial"],
        how="left"
    )
    cohort_controls = control_rows.merge(
        controls_pool, left_on="control_frn", right_on="frn", how="left"
    )
    cohort_controls["role"] = "control"
    cohort_controls["T_cut_to_use"] = cohort_controls["control_T_cut_artificial"]
    cohort_controls["match_id"] = cohort_controls["case_frn"]  # group id = caso

    # Para los controles, sus variables Grupo C son las CACHED y necesitan reconstrucción
    # Por ahora exportamos solo los identificadores y T_cut, el siguiente script
    # reconstruirá variables

    print(f"\n  Cohorte:")
    print(f"    Casos    : {len(cohort_cases):,}")
    print(f"    Controles: {len(cohort_controls):,} filas")
    print(f"    Total    : {len(cohort_cases) + len(cohort_controls):,}")

    # Verificar balance por license_type
    print(f"\n  Balance por license_type:")
    case_lt = cohort_cases["license_type"].value_counts()
    ctrl_lt = cohort_controls["license_type"].value_counts()
    print(f"  {'license_type':<10} {'cases':>8} {'controls':>10} {'ratio':>8}")
    for lt in sorted(set(case_lt.index) | set(ctrl_lt.index)):
        c = case_lt.get(lt, 0)
        x = ctrl_lt.get(lt, 0)
        r = (x/c) if c > 0 else float('nan')
        print(f"  {lt:<10} {c:>8} {x:>10} {r:>8.2f}")

    # Verificar balance de edad
    print(f"\n  Balance de age_at_T:")
    age_cases = cohort_cases["age_at_T_6m"]
    # Para controles, age = años entre incorporación y T_cut_artificial
    cohort_controls["age_at_T_artificial"] = (
        (cohort_controls["T_cut_artificial" if "T_cut_artificial" in cohort_controls.columns
                          else "control_T_cut_artificial"] - cohort_controls["incorporation_dt"])
        .dt.days / 365.25
    )
    age_controls = cohort_controls["age_at_T_artificial"]
    print(f"    Casos     : median={age_cases.median():.2f}, q25={age_cases.quantile(0.25):.2f}, q75={age_cases.quantile(0.75):.2f}")
    print(f"    Controles : median={age_controls.median():.2f}, q25={age_controls.quantile(0.25):.2f}, q75={age_controls.quantile(0.75):.2f}")


# ==============================================================================
# 6. EXPORTACIÓN
# ==============================================================================

section("6. EXPORTACIÓN")

if len(matches_df) > 0:
    matches_df.to_csv(DATA / "matched_pairs.csv", index=False)
    print(f"\n  → {DATA / 'matched_pairs.csv'} ({len(matches_df):,} filas)")

    # Cohorte: lista única de (firm, T_cut_to_use, role, match_id)
    cohort_min = pd.concat([
        cohort_cases[["frn", "T_cut_to_use", "role", "match_id", "license_type"]],
        cohort_controls.rename(columns={"frn": "frn"})[
            ["frn", "T_cut_to_use", "role", "match_id", "license_type"]
        ],
    ], ignore_index=True)
    cohort_min.to_csv(DATA / "matched_cohort.csv", index=False)
    print(f"  → {DATA / 'matched_cohort.csv'} ({len(cohort_min):,} filas)")

    # Reporte metodológico
    report = f"""
Matched Cohort — Reporte Metodológico
======================================

PARÁMETROS DE MATCHING
- k controles por caso: {K_CONTROLS}
- Tolerancia incorporación: ±{TOLERANCE_DAYS} días (~2 años)
- Match exacto: license_type, psc_regime_active
- Restricción: T_cut_artificial(control) < {T_CURRENT.date()}

RESULTADOS
- Casos totales: {n_cases_total:,}
- Casos matched: {n_cases_matched:,} ({n_cases_matched/n_cases_total:.1%})
- Casos sin match: {n_cases_unmatched:,} ({n_cases_unmatched/n_cases_total:.1%})
- Pares totales: {len(matches_df):,}
- Controles únicos: {n_controls_used:,}

ASIGNACIÓN DE T_CUT ARTIFICIAL
Para cada control, T_cut = incorporation_date_control + age_at_T_case.
Esto garantiza que el control se evalúa a la misma edad que el caso, neutralizando
el confounder de fecha de evaluación que el modelo v3 sin matching exhibía.

PRÓXIMO PASO
Reconstruir variables Grupo C para los controles con su T_cut_artificial,
usando el caché de Companies House (sin nuevas llamadas API).
"""
    with open(DATA / "matching_summary.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  → {DATA / 'matching_summary.txt'}")
else:
    print(f"\n  ⚠ No se generaron matches. Revisar tolerancia y filtros.")


print(f"""

==========================================================================
  SCRIPT 1 COMPLETADO
==========================================================================

Próximo paso: ejecutar rebuild_groupC_for_controls.py para reconstruir
las variables Grupo C de los controles con su T_cut_artificial.
""")
