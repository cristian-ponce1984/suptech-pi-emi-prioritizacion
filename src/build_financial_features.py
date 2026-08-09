"""
build_financial_features.py
============================
Construye variables financieras finales desde ixbrl_raw_facts.csv.

DISEÑO
------
1) Para cada documento, identifica contextos válidos (modo AGGRESSIVE filtra
   contextos dimensionales _Dim*). Si cobertura < 60%, RELAJA a PERMISSIVE.
2) Extrae 8 conceptos base: equity, NetAssetsLiabilities, creditors, etc.
3) Construye 6 variables + 2 flags + 1 índice compuesto.

OUTPUTS
-------
data/financial_features.csv
data/financial_extraction_log.csv

USO
---
    python build_financial_features.py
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
IN_CONTEXTS = DATA / "ixbrl_contexts.csv"
IN_MANIFEST = DATA / "ixbrl_manifest.csv"

OUT_FEATURES = DATA / "financial_features.csv"
OUT_LOG = DATA / "financial_extraction_log.csv"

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

MIN_COVERAGE_TO_RELAX = 0.60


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


def main():
    section("1. CARGA DE DATOS")

    print(f"\n[1.1] Leyendo {IN_FACTS}...")
    facts = pd.read_csv(IN_FACTS, low_memory=False)
    print(f"      {len(facts):,} facts")

    print(f"\n[1.2] Leyendo {IN_MANIFEST}...")
    manifest = pd.read_csv(IN_MANIFEST, low_memory=False)
    print(f"      {len(manifest):,} entradas")

    doc_to_frn = manifest[["document_id", "frn", "filing_date", "is_dormant"]].drop_duplicates()
    doc_to_frn["filing_date_parsed"] = pd.to_datetime(doc_to_frn["filing_date"], errors="coerce")

    # Pre-filtrar facts solo a conceptos de interés (acelera)
    all_locals = set().union(*CONCEPT_TAGS.values())
    facts_f = facts[facts["tag_local"].isin(all_locals)].copy()
    facts_f["period"] = facts_f["context_ref"].apply(classify_period)
    facts_f["is_dim"] = facts_f["context_ref"].apply(is_dimensional_context)
    print(f"\n      Facts de conceptos clave: {len(facts_f):,}")

    section("2. EXTRACCIÓN DE CONCEPTOS")

    def extract_for_mode(aggressive: bool) -> pd.DataFrame:
        print(f"\n      Modo: {'AGGRESSIVE' if aggressive else 'PERMISSIVE'}")
        if aggressive:
            ff = facts_f[~facts_f["is_dim"]].copy()
        else:
            ff = facts_f.copy()

        rows = []
        for doc_id, doc_facts in tqdm(ff.groupby("document_id"), desc="Docs"):
            r = {"document_id": doc_id}
            for concept, locals_set in CONCEPT_TAGS.items():
                matches = doc_facts[doc_facts["tag_local"].isin(locals_set)]
                if len(matches) == 0:
                    r[f"{concept}_current"] = np.nan
                    r[f"{concept}_prior"] = np.nan
                    continue

                # Current
                curr = matches[matches["period"] == "current"]
                if len(curr) == 0:
                    # fallback: tomar unclassified
                    curr = matches[matches["period"].isna()].head(3)
                cv = np.nan
                if len(curr) > 0:
                    nn = curr.dropna(subset=["value_numeric"])
                    if len(nn) > 0:
                        cv = nn.loc[nn["value_numeric"].abs().idxmax(), "value_numeric"]
                r[f"{concept}_current"] = cv

                # Prior
                prior = matches[matches["period"] == "prior"]
                pv = np.nan
                if len(prior) > 0:
                    nn = prior.dropna(subset=["value_numeric"])
                    if len(nn) > 0:
                        pv = nn.loc[nn["value_numeric"].abs().idxmax(), "value_numeric"]
                r[f"{concept}_prior"] = pv
            rows.append(r)

        return pd.DataFrame(rows)

    doc_concepts = extract_for_mode(aggressive=True)

    # Cobertura
    cov_equity = doc_concepts["equity_current"].notna().mean()
    cov_netassets = doc_concepts["net_assets_liabilities_current"].notna().mean()
    cov_curr_a = doc_concepts["current_assets_current"].notna().mean()
    cov_fix_a = doc_concepts["fixed_assets_current"].notna().mean()
    cov_creditors = doc_concepts["creditors_total_current"].notna().mean()

    print(f"\n      === COBERTURA AGGRESSIVE ({len(doc_concepts):,} docs) ===")
    print(f"      equity                : {cov_equity:.1%}")
    print(f"      net_assets_liabilities: {cov_netassets:.1%}")
    print(f"      current_assets        : {cov_curr_a:.1%}")
    print(f"      fixed_assets          : {cov_fix_a:.1%}")
    print(f"      creditors             : {cov_creditors:.1%}")

    key_cov = max(cov_equity, cov_netassets)
    if key_cov < MIN_COVERAGE_TO_RELAX:
        print(f"\n      ⚠ Cobertura clave < {MIN_COVERAGE_TO_RELAX:.0%}, RELAJANDO.")
        doc_concepts = extract_for_mode(aggressive=False)
        cov_equity = doc_concepts["equity_current"].notna().mean()
        cov_netassets = doc_concepts["net_assets_liabilities_current"].notna().mean()
        print(f"\n      === COBERTURA PERMISSIVE ===")
        print(f"      equity: {cov_equity:.1%}  net_assets: {cov_netassets:.1%}")
    else:
        print(f"\n      ✓ Cobertura suficiente, sin relajar.")

    section("3. VARIABLES DERIVADAS")

    for c in doc_concepts.columns:
        if c != "document_id":
            doc_concepts[c] = pd.to_numeric(doc_concepts[c], errors="coerce")

    # Equity efectivo (Equity OR NetAssetsLiabilities)
    doc_concepts["equity_eff_current"] = coalesce(
        doc_concepts["equity_current"], doc_concepts["net_assets_liabilities_current"]
    )
    doc_concepts["equity_eff_prior"] = coalesce(
        doc_concepts["equity_prior"], doc_concepts["net_assets_liabilities_prior"]
    )

    # Total assets v1: current + fixed
    v1c = doc_concepts["current_assets_current"].fillna(0) + doc_concepts["fixed_assets_current"].fillna(0)
    both_na_c = doc_concepts["current_assets_current"].isna() & doc_concepts["fixed_assets_current"].isna()
    v1c[both_na_c] = np.nan
    v1p = doc_concepts["current_assets_prior"].fillna(0) + doc_concepts["fixed_assets_prior"].fillna(0)
    both_na_p = doc_concepts["current_assets_prior"].isna() & doc_concepts["fixed_assets_prior"].isna()
    v1p[both_na_p] = np.nan

    # Total assets v2: equity + creditors
    v2c = doc_concepts["equity_eff_current"] + doc_concepts["creditors_total_current"]
    v2p = doc_concepts["equity_eff_prior"] + doc_concepts["creditors_total_prior"]

    doc_concepts["total_assets_current"] = coalesce(v1c, v2c)
    doc_concepts["total_assets_prior"] = coalesce(v1p, v2p)

    print(f"\n  Cobertura post-derivación:")
    print(f"    equity_eff_current   : {doc_concepts['equity_eff_current'].notna().mean():.1%}")
    print(f"    total_assets_current : {doc_concepts['total_assets_current'].notna().mean():.1%}")
    print(f"    profit_loss_current  : {doc_concepts['profit_loss_current'].notna().mean():.1%}")

    section("4. SELECCIÓN ÚLTIMO DOC POR FIRMA")

    doc_concepts = doc_concepts.merge(doc_to_frn, on="document_id", how="left")
    doc_concepts = doc_concepts.dropna(subset=["frn"])
    print(f"\n  Docs con FRN              : {len(doc_concepts):,}")

    with_data = doc_concepts.dropna(subset=["equity_eff_current"]).copy()
    print(f"  Con equity_eff útil       : {len(with_data):,}")

    with_data = with_data.sort_values(["frn", "filing_date_parsed"], ascending=[True, False])
    latest = with_data.drop_duplicates(subset=["frn"], keep="first").copy()
    print(f"  Firmas únicas             : {latest['frn'].nunique():,}")

    section("5. VARIABLES FINALES")

    out = latest[[
        "frn", "document_id", "filing_date", "is_dormant",
        "equity_eff_current", "equity_eff_prior",
        "total_assets_current", "total_assets_prior",
        "profit_loss_current",
    ]].rename(columns={
        "equity_eff_current": "equity",
        "equity_eff_prior": "equity_prior",
        "total_assets_current": "total_assets",
        "profit_loss_current": "profit_loss",
    }).copy()

    out["total_assets_log"] = np.log1p(out["total_assets"].clip(lower=0))
    out["equity_log"] = np.log1p(out["equity"].clip(lower=0))

    out["equity_ratio"] = np.where(
        (out["total_assets"].notna()) & (out["total_assets"] > 0),
        out["equity"] / out["total_assets"],
        np.nan
    )
    out["equity_ratio"] = out["equity_ratio"].clip(-1.0, 1.5)

    out["asset_growth_yoy"] = np.where(
        (out["total_assets_prior"].notna()) & (out["total_assets_prior"] > 0),
        (out["total_assets"] - out["total_assets_prior"]) / out["total_assets_prior"],
        np.nan
    )
    out["asset_growth_yoy"] = out["asset_growth_yoy"].clip(-1.0, 5.0)

    out["profit_loss_positive_flag"] = (out["profit_loss"] > 0).astype(int)
    out["dormant_accounts_flag"] = out["is_dormant"].fillna(0).astype(int)
    out["financial_data_missing"] = 0

    # financial_stress_proxy: índice compuesto
    nd = out["dormant_accounts_flag"] == 0
    sub = out[nd]
    if len(sub) > 10:
        def zscore(s):
            std = s.std(ddof=0)
            return (s - s.mean()) / (std if std > 1e-9 else 1.0)

        components = []
        if sub["equity_ratio"].notna().sum() > 0:
            components.append(-zscore(sub["equity_ratio"].fillna(sub["equity_ratio"].median())))
        if sub["asset_growth_yoy"].notna().sum() > 0:
            components.append(-zscore(sub["asset_growth_yoy"].fillna(0)))
        components.append(1.0 - sub["profit_loss_positive_flag"].astype(float))

        stress = sum(components) / len(components)
        out.loc[nd, "financial_stress_proxy"] = stress.values
        med = out["financial_stress_proxy"].median()
        out["financial_stress_proxy"] = out["financial_stress_proxy"].fillna(med)

    section("6. RESUMEN")

    print(f"\n  Firmas con datos financieros: {len(out):,}")
    print(f"\n  Distribución de variables clave:")
    for v in ["total_assets_log", "equity_log", "equity_ratio", "asset_growth_yoy",
              "profit_loss_positive_flag", "dormant_accounts_flag", "financial_stress_proxy"]:
        if v in out.columns:
            s = out[v]
            print(f"    {v:30s}: n={s.notna().sum():>4}  "
                  f"mean={s.mean():+.3f}  std={s.std():.3f}  "
                  f"min={s.min():+.3f}  max={s.max():+.3f}")

    section("7. EXPORTACIÓN")

    final_cols = [
        "frn", "document_id", "filing_date",
        "equity", "equity_prior", "total_assets", "total_assets_prior", "profit_loss",
        "total_assets_log", "equity_log", "equity_ratio", "asset_growth_yoy",
        "profit_loss_positive_flag", "dormant_accounts_flag",
        "financial_data_missing", "financial_stress_proxy",
    ]
    final_cols = [c for c in final_cols if c in out.columns]
    out[final_cols].to_csv(OUT_FEATURES, index=False)
    print(f"\n  → {OUT_FEATURES}  ({len(out):,} filas × {len(final_cols)} cols)")

    log_df = doc_concepts[[
        "document_id", "frn", "filing_date",
        "equity_eff_current", "total_assets_current", "profit_loss_current",
    ]].copy()
    log_df.to_csv(OUT_LOG, index=False)
    print(f"  → {OUT_LOG}  ({len(log_df):,} filas)")

    print(f"""

Próximo paso: integrar financial_features.csv al dataset_step3 e estimar
el modelo completo con las nuevas variables.
""")


if __name__ == "__main__":
    main()
