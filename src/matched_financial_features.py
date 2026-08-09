"""
matched_financial_features.py
==============================
CAMINO 3 — FASE A
Construye variables financieras (iXBRL) para la cohorte matched usando el
T_cut_artificial específico de cada firma. Verifica si la cobertura es
simétrica entre casos y controles.

DECISIÓN DE PREREGISTRO
-----------------------
Si la diferencia de cobertura (casos vs controles matched) es:
  - <10 pp → COBERTURA SIMÉTRICA → integrar al modelo
  - 10-20 pp → MARGINALMENTE ASIMÉTRICA → decisión manual
  - >20 pp → ASIMÉTRICA → confirmar limitación, no integrar

INSUMOS
-------
data/groupC_matched_cases.csv
data/groupC_matched_controls.csv
data/ixbrl_raw_facts.csv
data/ixbrl_manifest.csv

OUTPUTS
-------
data/matched_financial_features.csv
data/matched_financial_diagnostic.txt

USO
---
    python matched_financial_features.py
"""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


DATA = Path("data")
CASES_FILE = DATA / "groupC_matched_cases.csv"
CONTROLS_FILE = DATA / "groupC_matched_controls.csv"
IN_FACTS = DATA / "ixbrl_raw_facts.csv"
IN_MANIFEST = DATA / "ixbrl_manifest.csv"

OUT_FEATURES = DATA / "matched_financial_features.csv"
OUT_DIAGNOSTIC = DATA / "matched_financial_diagnostic.txt"

# Mapeo de conceptos (mismo que en build_financial_features_temporal.py)
CONCEPT_TAGS = {
    "equity": {"Equity"},
    "net_assets_liabilities": {"NetAssetsLiabilities"},
    "creditors_total": {"Creditors"},
    "current_assets": {"CurrentAssets"},
    "fixed_assets": {"FixedAssets"},
    "profit_loss": {"ProfitLoss"},
}

DIM_PATTERN = re.compile(r"_Dim\d+", re.IGNORECASE)
CURRENT_PATTERNS = re.compile(r"(curryearend|currentyearend|currentyear)", re.IGNORECASE)
PRIOR_PATTERNS = re.compile(
    r"(curryearstart|compyearend|comparativeyear|prioryearend|prevy)", re.IGNORECASE
)


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


def classify_period(ctx_id) -> str | None:
    if not ctx_id or pd.isna(ctx_id):
        return None
    s = str(ctx_id)
    if CURRENT_PATTERNS.search(s):
        return "current"
    if PRIOR_PATTERNS.search(s):
        return "prior"
    return None


def is_dimensional_context(ctx_id) -> bool:
    if not ctx_id or pd.isna(ctx_id):
        return False
    return bool(DIM_PATTERN.search(str(ctx_id)))


def coalesce(*cols):
    result = cols[0].copy()
    for c in cols[1:]:
        result = result.where(result.notna(), c)
    return result


def extract_concepts(doc_facts: pd.DataFrame) -> dict:
    """Extrae conceptos de un documento (modo aggressive)."""
    out = {}
    valid = doc_facts[~doc_facts["is_dim"]].copy()
    for concept_name, local_names in CONCEPT_TAGS.items():
        matches = valid[valid["tag_local"].isin(local_names)]
        if len(matches) == 0:
            out[concept_name] = np.nan
            continue
        curr = matches[matches["period"] == "current"]
        if len(curr) == 0:
            curr = matches[matches["period"].isna()].head(3)
        cv = np.nan
        if len(curr) > 0:
            nn = curr.dropna(subset=["value_numeric"])
            if len(nn) > 0:
                cv = nn.loc[nn["value_numeric"].abs().idxmax(), "value_numeric"]
        out[concept_name] = cv
    return out


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Casos matched...")
cases = pd.read_csv(CASES_FILE, low_memory=False)
cases["frn"] = cases["frn"].astype(str)
cases["T_cut_artificial"] = pd.to_datetime(cases["T_cut_artificial"], errors="coerce")
print(f"      {len(cases):,}")

print(f"\n[1.2] Controles matched...")
controls = pd.read_csv(CONTROLS_FILE, low_memory=False)
controls["frn"] = controls["frn"].astype(str)
controls["T_cut_artificial"] = pd.to_datetime(controls["T_cut_artificial"], errors="coerce")
print(f"      {len(controls):,}")

# Universo a procesar: cada firma con su T_cut respectivo
cohort_keys = pd.concat([
    cases[["frn", "T_cut_artificial"]].assign(role="case"),
    controls[["frn", "T_cut_artificial"]].assign(role="control"),
], ignore_index=True)
print(f"\n      Total tuplas (frn, T_cut): {len(cohort_keys):,}")
# NB: si un control se usa varias veces con T_cut distintos, aparece varias veces

print(f"\n[1.3] Cargando facts iXBRL...")
facts = pd.read_csv(IN_FACTS, low_memory=False)
print(f"      {len(facts):,} facts")

print(f"\n[1.4] Cargando manifest...")
manifest = pd.read_csv(IN_MANIFEST, low_memory=False)
manifest["frn"] = manifest["frn"].astype(str)
manifest["filing_date_parsed"] = pd.to_datetime(manifest["filing_date"], errors="coerce")
print(f"      {len(manifest):,} entradas")

# Pre-procesar facts
all_locals = set().union(*CONCEPT_TAGS.values())
facts_f = facts[facts["tag_local"].isin(all_locals)].copy()
facts_f["period"] = facts_f["context_ref"].apply(classify_period)
facts_f["is_dim"] = facts_f["context_ref"].apply(is_dimensional_context)
print(f"      Facts de conceptos clave: {len(facts_f):,}")


# ==============================================================================
# 2. EXTRACCIÓN DE CONCEPTOS POR DOCUMENTO (una sola vez)
# ==============================================================================

section("2. EXTRACCIÓN DE CONCEPTOS POR DOC")

print(f"\n  Extrayendo conceptos (modo aggressive)...")
rows = []
for doc_id, doc_facts in tqdm(facts_f.groupby("document_id"), desc="Docs"):
    c = extract_concepts(doc_facts)
    c["document_id"] = doc_id
    rows.append(c)
doc_concepts = pd.DataFrame(rows)

for c in doc_concepts.columns:
    if c != "document_id":
        doc_concepts[c] = pd.to_numeric(doc_concepts[c], errors="coerce")

# Equity efectivo + total assets derivados
doc_concepts["equity_eff"] = coalesce(
    doc_concepts["equity"], doc_concepts["net_assets_liabilities"]
)
v1 = doc_concepts["current_assets"].fillna(0) + doc_concepts["fixed_assets"].fillna(0)
both_na = doc_concepts["current_assets"].isna() & doc_concepts["fixed_assets"].isna()
v1[both_na] = np.nan
v2 = doc_concepts["equity_eff"] + doc_concepts["creditors_total"]
doc_concepts["total_assets_derived"] = coalesce(v1, v2)

# Merge con manifest (FRN, filing_date)
doc_concepts = doc_concepts.merge(
    manifest[["document_id", "frn", "filing_date_parsed"]].drop_duplicates(),
    on="document_id", how="left"
)
doc_concepts = doc_concepts.dropna(subset=["frn", "filing_date_parsed"])
print(f"\n  Docs con FRN y filing_date: {len(doc_concepts):,}")


# ==============================================================================
# 3. SELECCIÓN POR FIRMA-TUPLA (last iXBRL pre-T_cut_artificial)
# ==============================================================================

section("3. SELECCIÓN PRE-T_CUT")

# Para cada tupla (frn, T_cut_artificial), buscar el último iXBRL pre-T
print(f"\n  Matching tuplas con iXBRL pre-T_cut...")
results = []
no_data_count = 0
for _, row in tqdm(cohort_keys.iterrows(), total=len(cohort_keys), desc="Tuplas"):
    frn = row["frn"]
    T_cut = row["T_cut_artificial"]
    role = row["role"]

    if pd.isna(T_cut):
        no_data_count += 1
        continue

    firm_docs = doc_concepts[doc_concepts["frn"] == frn].copy()
    if len(firm_docs) == 0:
        results.append({
            "frn": frn, "T_cut_artificial": T_cut, "role": role,
            "has_ixbrl_pre_T": 0,
            "equity": np.nan, "total_assets": np.nan, "profit_loss": np.nan,
        })
        continue

    pre_T = firm_docs[firm_docs["filing_date_parsed"] < T_cut].copy()
    if len(pre_T) == 0:
        results.append({
            "frn": frn, "T_cut_artificial": T_cut, "role": role,
            "has_ixbrl_pre_T": 0,
            "equity": np.nan, "total_assets": np.nan, "profit_loss": np.nan,
        })
        continue

    # Último pre-T
    last = pre_T.sort_values("filing_date_parsed", ascending=False).iloc[0]
    results.append({
        "frn": frn,
        "T_cut_artificial": T_cut,
        "role": role,
        "has_ixbrl_pre_T": 1,
        "fin_document_id": last["document_id"],
        "fin_filing_date": last["filing_date_parsed"],
        "equity": last["equity_eff"],
        "total_assets": last["total_assets_derived"],
        "profit_loss": last["profit_loss"],
    })

res_df = pd.DataFrame(results)
print(f"\n  Procesadas: {len(res_df):,}")


# ==============================================================================
# 4. DIAGNÓSTICO DE COBERTURA — EL TEST CRÍTICO
# ==============================================================================

section("4. DIAGNÓSTICO DE COBERTURA POR ROLE")

case_rows = res_df[res_df["role"] == "case"]
ctrl_rows = res_df[res_df["role"] == "control"]

cov_cases = case_rows["has_ixbrl_pre_T"].mean()
cov_ctrls = ctrl_rows["has_ixbrl_pre_T"].mean()
diff = cov_ctrls - cov_cases

print(f"\n  Cobertura iXBRL pre-T_cut:")
print(f"    Casos    : {case_rows['has_ixbrl_pre_T'].sum():>5}/{len(case_rows):<5} ({cov_cases:.1%})")
print(f"    Controles: {ctrl_rows['has_ixbrl_pre_T'].sum():>5}/{len(ctrl_rows):<5} ({cov_ctrls:.1%})")
print(f"    Diferencia (controles - casos): {diff*100:+.1f} puntos porcentuales")

# Decisión preregistro
print(f"\n  DECISIÓN PREREGISTRO:")
abs_diff = abs(diff)
if abs_diff < 0.10:
    decision = "COBERTURA SIMÉTRICA — viable integrar al modelo"
    integrate = True
elif abs_diff < 0.20:
    decision = "MARGINALMENTE ASIMÉTRICA — decisión manual requerida"
    integrate = None
else:
    decision = "ASIMÉTRICA — confirmar limitación, NO integrar"
    integrate = False

print(f"    Diferencia: {abs_diff*100:.1f}pp")
print(f"    {decision}")


# ==============================================================================
# 5. SI HAY DATOS: CONSTRUIR VARIABLES DERIVADAS
# ==============================================================================

section("5. CONSTRUIR VARIABLES DERIVADAS")

with_data = res_df[res_df["has_ixbrl_pre_T"] == 1].copy()
print(f"\n  Tuplas con datos: {len(with_data):,}")

if len(with_data) > 10:
    with_data["total_assets_log"] = np.log1p(with_data["total_assets"].clip(lower=0))
    with_data["equity_log"] = np.log1p(with_data["equity"].clip(lower=0))
    with_data["equity_ratio"] = np.where(
        (with_data["total_assets"].notna()) & (with_data["total_assets"] > 0),
        with_data["equity"] / with_data["total_assets"],
        np.nan
    )
    with_data["equity_ratio"] = with_data["equity_ratio"].clip(-1.0, 1.5)
    with_data["profit_loss_positive_flag"] = (with_data["profit_loss"] > 0).astype(int)

    # Merge back con res_df
    res_df = res_df.merge(
        with_data[["frn", "T_cut_artificial",
                    "total_assets_log", "equity_log", "equity_ratio",
                    "profit_loss_positive_flag"]],
        on=["frn", "T_cut_artificial"], how="left"
    )

    # Comparación caso vs control en variables financieras
    print(f"\n  Comparación financiera (entre los que SÍ tienen datos):")
    print(f"  {'Variable':<35} {'Casos med':>12} {'Ctrls med':>12} {'ratio':>10}")
    print("-" * 70)
    for v in ["total_assets_log", "equity_log", "equity_ratio", "profit_loss_positive_flag"]:
        cv = res_df[res_df["role"] == "case"][v].dropna()
        ctrlv = res_df[res_df["role"] == "control"][v].dropna()
        if len(cv) > 5 and len(ctrlv) > 5:
            c_med = cv.median()
            x_med = ctrlv.median()
            ratio = (c_med / x_med) if abs(x_med) > 1e-9 else float('nan')
            print(f"  {v:<35} {c_med:>12.3f} {x_med:>12.3f} {ratio:>10.3f}")


# ==============================================================================
# 6. EXPORTACIÓN Y REPORTE
# ==============================================================================

section("6. EXPORTACIÓN")

res_df.to_csv(OUT_FEATURES, index=False)
print(f"\n  → {OUT_FEATURES} ({len(res_df):,} filas)")

report = f"""
============================================================
MATCHED FINANCIAL FEATURES — DIAGNÓSTICO
============================================================

UNIVERSO
  Casos matched   : {len(case_rows):,}
  Controles match : {len(ctrl_rows):,}

COBERTURA iXBRL pre-T_cut_artificial
  Casos    : {cov_cases:.1%}  ({case_rows['has_ixbrl_pre_T'].sum()}/{len(case_rows)})
  Controles: {cov_ctrls:.1%}  ({ctrl_rows['has_ixbrl_pre_T'].sum()}/{len(ctrl_rows)})
  Diferencia: {diff*100:+.1f}pp

DECISIÓN PREREGISTRO
  |Diferencia| = {abs_diff*100:.1f}pp
  Umbrales: <10pp simétrica | 10-20pp marginal | >20pp asimétrica
  → {decision}

INTERPRETACIÓN
  Si SIMÉTRICA: los controles matched (de edad equivalente a casos) tienen
    cobertura iXBRL similar a casos. El bloque financiero puede integrarse
    al modelo sin introducir leakage por ausencia.
  Si ASIMÉTRICA: aun matchear no resuelve el problema estructural — las
    firmas y=1 en edades jóvenes siguen sub-reportando iXBRL versus
    firmas y=0 de misma edad.

PRÓXIMO PASO
  Si SIMÉTRICA → script para integrar al modelo (Fase B)
  Si ASIMÉTRICA → documentar limitación con esta evidencia directa
"""

with open(OUT_DIAGNOSTIC, "w", encoding="utf-8") as f:
    f.write(report)
print(f"  → {OUT_DIAGNOSTIC}")

print(report)


print(f"""
==========================================================================
  FASE A COMPLETADA
==========================================================================
""")
