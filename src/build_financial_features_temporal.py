"""
build_financial_features_temporal.py
=====================================
FASE 2 — Reconstrucción de variables financieras con snapshot temporal.

Para cada firma, selecciona el último iXBRL con `filing_date < T_cut`
(opción 1 acordada: más permisivo, más cobertura).

3 versiones generadas (una por buffer):
  - financial_features_3m.csv
  - financial_features_6m.csv
  - financial_features_12m.csv

Variables construidas (Opción C ya acordada en Fase iXBRL original):
  - total_assets_log
  - equity_log
  - equity_ratio (de control, puede entrar al modelo si tiene varianza)
  - profit_loss_positive_flag (de control)
  - financial_data_missing (flag)
  - financial_stress_proxy (índice compuesto)

INSUMOS
-------
- data/ixbrl_raw_facts.csv          (de parse_ixbrl_facts.py)
- data/ixbrl_manifest.csv           (de build_ixbrl_manifest.py)
- data/dataset_step1.csv            (para FRN y status_effective_date)
- data/groupC_temporal_*_v2.csv     (para tomar T_cut por firma)

USO
---
    python build_financial_features_temporal.py
"""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(".")
DATA = ROOT / "data"

IN_FACTS = DATA / "ixbrl_raw_facts.csv"
IN_MANIFEST = DATA / "ixbrl_manifest.csv"
IN_STEP1 = DATA / "dataset_step1.csv"

# Por cada buffer leemos el archivo de groupC_v2 para tomar T_cut
GROUPC_FILES = {
    "3m": DATA / "groupC_temporal_3m_v2.csv",
    "6m": DATA / "groupC_temporal_6m_v2.csv",
    "12m": DATA / "groupC_temporal_12m_v2.csv",
}

# Mapeo de conceptos contables a tag_locals
CONCEPT_TAGS = {
    "equity": {"Equity"},
    "net_assets_liabilities": {"NetAssetsLiabilities"},
    "creditors_total": {"Creditors"},
    "current_assets": {"CurrentAssets"},
    "fixed_assets": {"FixedAssets"},
    "intangible_assets": {"IntangibleAssets"},
    "ppe": {"PropertyPlantEquipment"},
    "profit_loss": {"ProfitLoss"},
    "cash": {"CashBankOnHand"},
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


def coalesce(*cols: pd.Series) -> pd.Series:
    result = cols[0].copy()
    for c in cols[1:]:
        result = result.where(result.notna(), c)
    return result


def extract_concepts_for_doc(doc_facts: pd.DataFrame) -> dict:
    """Extrae los conceptos para un documento. Modo aggressive (sin Dim*)."""
    out = {}
    valid = doc_facts[~doc_facts["is_dim"]].copy()

    for concept_name, local_names in CONCEPT_TAGS.items():
        matches = valid[valid["tag_local"].isin(local_names)]
        if len(matches) == 0:
            out[f"{concept_name}_current"] = np.nan
            continue

        curr = matches[matches["period"] == "current"]
        if len(curr) == 0:
            curr = matches[matches["period"].isna()].head(3)

        cv = np.nan
        if len(curr) > 0:
            nn = curr.dropna(subset=["value_numeric"])
            if len(nn) > 0:
                cv = nn.loc[nn["value_numeric"].abs().idxmax(), "value_numeric"]
        out[f"{concept_name}_current"] = cv

    return out


# ==============================================================================
# 1. CARGA
# ==============================================================================

section("1. CARGA")

print(f"\n[1.1] Leyendo {IN_FACTS}...")
facts = pd.read_csv(IN_FACTS, low_memory=False)
print(f"      {len(facts):,} facts")

print(f"\n[1.2] Leyendo {IN_MANIFEST}...")
manifest = pd.read_csv(IN_MANIFEST, low_memory=False)
print(f"      {len(manifest):,} entradas")

# Pre-procesar facts (clasificación periodo + filtro dimensional)
all_locals = set().union(*CONCEPT_TAGS.values())
facts_f = facts[facts["tag_local"].isin(all_locals)].copy()
facts_f["period"] = facts_f["context_ref"].apply(classify_period)
facts_f["is_dim"] = facts_f["context_ref"].apply(is_dimensional_context)
print(f"      Facts de conceptos clave: {len(facts_f):,}")

# Preparar manifest
manifest["filing_date_parsed"] = pd.to_datetime(manifest["filing_date"], errors="coerce")
manifest["frn"] = manifest["frn"].astype(str).str.strip()


# ==============================================================================
# 2. EXTRACCIÓN DE CONCEPTOS POR DOCUMENTO (una vez para todos los buffers)
# ==============================================================================

section("2. EXTRACCIÓN DE CONCEPTOS POR DOCUMENTO")

print(f"\n  Extrayendo conceptos de cada documento (modo aggressive)...")
rows = []
for doc_id, doc_facts in tqdm(facts_f.groupby("document_id"), desc="Docs"):
    concepts = extract_concepts_for_doc(doc_facts)
    concepts["document_id"] = doc_id
    rows.append(concepts)

doc_concepts = pd.DataFrame(rows)

# Tipos numéricos
for c in doc_concepts.columns:
    if c != "document_id":
        doc_concepts[c] = pd.to_numeric(doc_concepts[c], errors="coerce")

# Equity efectivo
doc_concepts["equity_eff_current"] = coalesce(
    doc_concepts["equity_current"], doc_concepts["net_assets_liabilities_current"]
)

# Total assets: v1 (current + fixed) o fallback v2 (equity + creditors)
v1c = doc_concepts["current_assets_current"].fillna(0) + doc_concepts["fixed_assets_current"].fillna(0)
both_na = doc_concepts["current_assets_current"].isna() & doc_concepts["fixed_assets_current"].isna()
v1c[both_na] = np.nan
v2c = doc_concepts["equity_eff_current"] + doc_concepts["creditors_total_current"]
doc_concepts["total_assets_current"] = coalesce(v1c, v2c)

print(f"\n  Cobertura por concepto (todos los docs):")
for c in ["equity_eff_current", "total_assets_current", "profit_loss_current"]:
    cov = doc_concepts[c].notna().mean()
    print(f"    {c:30s}: {cov:.1%}")

# Merge con manifest para tener FRN y filing_date
doc_meta = manifest[["document_id", "frn", "filing_date_parsed"]].drop_duplicates()
doc_concepts = doc_concepts.merge(doc_meta, on="document_id", how="left")
doc_concepts = doc_concepts.dropna(subset=["frn", "filing_date_parsed"])
print(f"\n  Documentos con FRN y filing_date válidos: {len(doc_concepts):,}")


# ==============================================================================
# 3. SELECCIÓN POR BUFFER + CONSTRUCCIÓN DE VARIABLES
# ==============================================================================

section("3. SELECCIÓN POR BUFFER")


def build_features_for_buffer(buf_name: str):
    """Para cada FRN, selecciona el último iXBRL con filing_date < T_cut."""
    print(f"\n  Buffer {buf_name}:")

    # Cargar T_cut por FRN del archivo de Fase 1 v2
    gc_path = GROUPC_FILES[buf_name]
    gc = pd.read_csv(gc_path)
    gc["frn"] = gc["frn"].astype(str).str.strip()
    t_col = f"T_cut_{buf_name}"
    gc[t_col] = pd.to_datetime(gc[t_col], errors="coerce")
    frn_to_T = gc[["frn", t_col]].dropna()
    print(f"    Firmas con T_cut: {len(frn_to_T):,}")

    # Merge con doc_concepts
    merged = doc_concepts.merge(frn_to_T, on="frn", how="inner")
    print(f"    Pares (frn, doc): {len(merged):,}")

    # Filtrar: solo docs con filing_date < T_cut
    merged["valid"] = merged["filing_date_parsed"] < merged[t_col]
    valid = merged[merged["valid"]].copy()
    print(f"    Pares con filing < T_cut: {len(valid):,}")

    # Por cada FRN, tomar el más reciente
    valid = valid.sort_values(["frn", "filing_date_parsed"], ascending=[True, False])
    latest = valid.drop_duplicates(subset=["frn"], keep="first").copy()
    print(f"    Firmas con al menos 1 iXBRL pre-T_cut: {latest['frn'].nunique():,}")

    # Construir variables finales
    out = pd.DataFrame({
        "frn": latest["frn"].values,
        "fin_document_id": latest["document_id"].values,
        "fin_filing_date": latest["filing_date_parsed"].dt.strftime("%Y-%m-%d").values,
        "equity": latest["equity_eff_current"].values,
        "total_assets": latest["total_assets_current"].values,
        "profit_loss": latest["profit_loss_current"].values,
    })

    out["total_assets_log"] = np.log1p(out["total_assets"].clip(lower=0))
    out["equity_log"] = np.log1p(out["equity"].clip(lower=0))

    out["equity_ratio"] = np.where(
        (out["total_assets"].notna()) & (out["total_assets"] > 0),
        out["equity"] / out["total_assets"],
        np.nan
    )
    out["equity_ratio"] = out["equity_ratio"].clip(-1.0, 1.5)

    out["profit_loss_positive_flag"] = (out["profit_loss"] > 0).astype(int)
    out["financial_data_missing"] = 0  # estas son las que TIENEN dato

    # Stress proxy (compuesto)
    if len(out) > 10:
        def zscore(s):
            std = s.std(ddof=0)
            return (s - s.mean()) / (std if std > 1e-9 else 1.0)
        comps = []
        if out["equity_ratio"].notna().sum() > 0:
            comps.append(-zscore(out["equity_ratio"].fillna(out["equity_ratio"].median())))
        comps.append(1.0 - out["profit_loss_positive_flag"].astype(float))
        if comps:
            out["financial_stress_proxy"] = sum(comps) / len(comps)

    return out


outputs = {}
for buf_name in ["3m", "6m", "12m"]:
    df_out = build_features_for_buffer(buf_name)
    outputs[buf_name] = df_out
    out_path = DATA / f"financial_features_{buf_name}.csv"
    df_out.to_csv(out_path, index=False)
    print(f"    → {out_path}")


# ==============================================================================
# 4. RESUMEN COMPARATIVO
# ==============================================================================

section("4. RESUMEN COMPARATIVO POR BUFFER")

print(f"\n  Cobertura financiera por buffer:")
# Cuántas firmas matched total
step1 = pd.read_csv(IN_STEP1, low_memory=False)
n_matched = (step1["matched"] == True).sum()
print(f"  Total matched: {n_matched:,}")

for buf in ["3m", "6m", "12m"]:
    n = len(outputs[buf])
    pct = n / n_matched
    print(f"  Buffer {buf}: {n:,} firmas con iXBRL pre-T_cut ({pct:.1%})")

print(f"\n  Distribución de total_assets_log (buffer 6m):")
print(outputs["6m"]["total_assets_log"].describe().round(2).to_string())

print(f"\n  Distribución de equity_ratio (buffer 6m):")
print(outputs["6m"]["equity_ratio"].describe().round(3).to_string())


# ==============================================================================
# 5. CHEQUEO POR y_event (buffer 6m)
# ==============================================================================

section("5. CHEQUEO DE LEAKAGE FINANCIERO (buffer 6m)")

# Merge con y_event
y_data = step1[step1["matched"] == True][["frn", "y_event", "status_group"]].copy()
y_data["frn"] = y_data["frn"].astype(str).str.strip()
check = outputs["6m"].merge(y_data, on="frn", how="left")

print(f"\n  Comparación y=0 vs y=1 (entre firmas con iXBRL pre-T_cut):")
print(f"{'Variable':<35} {'y=0 med':>12} {'y=1 med':>12} {'ratio':>10}")
print("-" * 70)

for v in ["total_assets_log", "equity_log", "equity_ratio",
          "profit_loss_positive_flag", "financial_stress_proxy"]:
    if v not in check.columns:
        continue
    m0 = check[check["y_event"] == 0][v].median()
    m1 = check[check["y_event"] == 1][v].median()
    ratio = (m1 / m0) if abs(m0) > 1e-9 else float('nan')
    print(f"{v:<35} {m0:>12.3f} {m1:>12.3f} {ratio:>10.3f}")

# Cobertura por y_event
print(f"\n  Cobertura por y_event (buffer 6m):")
for ye in [0, 1]:
    matched_ye = y_data[y_data["y_event"] == ye]
    has_fin = check[check["y_event"] == ye]
    pct = len(has_fin) / len(matched_ye) if len(matched_ye) > 0 else 0
    print(f"    y={ye}: {len(has_fin):,}/{len(matched_ye):,} ({pct:.1%}) con iXBRL pre-T_cut")


print(f"""

==========================================================================
  FASE 2 COMPLETADA
==========================================================================

Outputs:
  ✓ data/financial_features_3m.csv
  ✓ data/financial_features_6m.csv
  ✓ data/financial_features_12m.csv

Próximo paso: Fase 3 - integrar todo en dataset final + PCA reconstruido.
""")
