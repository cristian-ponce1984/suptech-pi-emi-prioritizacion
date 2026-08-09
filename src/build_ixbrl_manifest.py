"""
build_ixbrl_manifest.py
========================
Construye un manifiesto de los accounts filings disponibles para cada firma
matched, leyendo el caché del Grupo C (cache/ch_filings/).

NO HACE LLAMADAS A LA API. Solo analiza datos ya cacheados.

OBJETIVO
--------
Para cada firma con datos en CH, identificar:
  - ¿Tiene accounts filings recuperables?
  - ¿Cuántos años de historia?
  - ¿Cuándo se presentaron los últimos 2 (último año + año anterior)?
  - ¿Hay flag de dormant / abbreviated?
  - ¿Hay document_id para descargar el iXBRL?

OUTPUTS
-------
data/ixbrl_manifest.csv     - una fila por filing relevante seleccionado
                                (~2.889 firmas × 1-2 filings = ~3.000-5.700 filas)
data/ixbrl_manifest_summary.csv  - resumen por firma (cobertura, antiguedad)

USO
---
    python build_ixbrl_manifest.py
"""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter

import pandas as pd


ROOT = Path(".")
DATA = ROOT / "data"
CACHE_FILINGS = ROOT / "cache" / "ch_filings"

INPUT_DATASET = DATA / "dataset_step1.csv"
OUT_MANIFEST = DATA / "ixbrl_manifest.csv"
OUT_SUMMARY = DATA / "ixbrl_manifest_summary.csv"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


section("1. CARGA DE DATOS")

print(f"\n[1.1] Leyendo {INPUT_DATASET}...")
df = pd.read_csv(INPUT_DATASET, low_memory=False)
matched = df[df["matched"] == True].copy()
print(f"      Firmas matched: {len(matched):,}")

print(f"\n[1.2] Verificando caché en {CACHE_FILINGS}...")
if not CACHE_FILINGS.exists():
    raise FileNotFoundError(f"No existe {CACHE_FILINGS}. Corre extract_ch_groupC.py extract primero.")
cache_files = list(CACHE_FILINGS.glob("*.json"))
print(f"      Archivos cacheados: {len(cache_files):,}")


section("2. ANÁLISIS DE ACCOUNTS FILINGS POR FIRMA")

manifest_rows = []
summary_rows = []
no_cache = 0
no_accounts = 0
total_accounts_filings = 0
total_with_doc_id = 0

for _, row in matched.iterrows():
    frn = row["frn"]
    cn = str(row["ch_company_number"]).strip()
    if not cn or cn in ("nan", "None"):
        no_cache += 1
        continue
    if cn.isdigit() and len(cn) < 8:
        cn = cn.zfill(8)

    cache_path = CACHE_FILINGS / f"{cn}.json"
    if not cache_path.exists():
        no_cache += 1
        continue

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        no_cache += 1
        continue

    items = data.get("items", []) or []
    accounts_filings = []

    for item in items:
        category = (item.get("category") or "").lower()
        if category != "accounts":
            continue

        date = item.get("date")
        description = item.get("description", "") or ""
        descr_values = item.get("description_values", {}) or {}
        made_up_date = descr_values.get("made_up_date") or descr_values.get("made_up_to")
        action_date = item.get("action_date")
        period_end = made_up_date or action_date

        is_dormant = "dormant" in description.lower()
        is_micro = "micro" in description.lower()
        is_small = "small" in description.lower()
        is_full = "full" in description.lower() or "group" in description.lower()
        is_abbreviated = "abbreviated" in description.lower() or "abridged" in description.lower()

        links = item.get("links", {}) or {}
        doc_metadata_link = links.get("document_metadata") or ""
        document_id = ""
        if doc_metadata_link:
            parts = doc_metadata_link.rstrip("/").split("/")
            if parts:
                document_id = parts[-1]

        accounts_filings.append({
            "frn": frn,
            "ch_company_number": cn,
            "filing_date": date,
            "period_end": period_end,
            "description": description,
            "is_dormant": int(is_dormant),
            "is_micro": int(is_micro),
            "is_small": int(is_small),
            "is_full": int(is_full),
            "is_abbreviated": int(is_abbreviated),
            "document_id": document_id,
            "has_document_link": int(bool(document_id)),
            "transaction_id": item.get("transaction_id", ""),
        })

    if not accounts_filings:
        no_accounts += 1
        summary_rows.append({
            "frn": frn, "ch_company_number": cn,
            "n_accounts_filings": 0, "n_with_doc_id": 0,
            "latest_filing_date": None, "second_latest_filing_date": None,
            "years_of_history": 0, "any_dormant": 0, "any_full": 0,
        })
        continue

    accounts_filings.sort(key=lambda x: x["filing_date"] or "", reverse=True)

    n_filings = len(accounts_filings)
    n_with_doc = sum(f["has_document_link"] for f in accounts_filings)
    total_accounts_filings += n_filings
    total_with_doc_id += n_with_doc

    latest = accounts_filings[0]
    second = accounts_filings[1] if n_filings > 1 else None

    if n_filings > 1 and accounts_filings[-1]["filing_date"] and accounts_filings[0]["filing_date"]:
        try:
            yrs = (pd.to_datetime(accounts_filings[0]["filing_date"])
                   - pd.to_datetime(accounts_filings[-1]["filing_date"])).days / 365.25
        except Exception:
            yrs = 0
    else:
        yrs = 0

    summary_rows.append({
        "frn": frn, "ch_company_number": cn,
        "n_accounts_filings": n_filings,
        "n_with_doc_id": n_with_doc,
        "latest_filing_date": latest["filing_date"],
        "second_latest_filing_date": second["filing_date"] if second else None,
        "years_of_history": round(yrs, 1),
        "any_dormant": int(any(f["is_dormant"] for f in accounts_filings)),
        "any_full": int(any(f["is_full"] for f in accounts_filings)),
    })

    selected = [f for f in accounts_filings if f["has_document_link"]][:2]
    for i, f in enumerate(selected):
        f["recency_rank"] = i + 1
        manifest_rows.append(f)

print(f"\n      Procesadas con caché: {len(matched) - no_cache:,}")
print(f"      Sin caché          : {no_cache}")
print(f"      Sin accounts       : {no_accounts}")


section("3. RESUMEN DEL MANIFIESTO")

manifest_df = pd.DataFrame(manifest_rows)
summary_df = pd.DataFrame(summary_rows)

print(f"\n[3.1] Total accounts filings disponibles : {total_accounts_filings:,}")
print(f"      Con document_id (descargables)    : {total_with_doc_id:,} "
      f"({total_with_doc_id/max(total_accounts_filings,1):.1%})")
print(f"      Filas seleccionadas en manifest   : {len(manifest_df):,}")

print(f"\n[3.2] Distribución por años de historia (firmas):")
yrs_buckets = pd.cut(summary_df["years_of_history"],
                      bins=[-0.01, 0.5, 2, 5, 10, 100],
                      labels=["0", "1-2", "3-5", "6-10", "10+"])
print(yrs_buckets.value_counts().sort_index().to_string())

print(f"\n[3.3] Cobertura por firma:")
print(f"  Sin accounts                            : {(summary_df['n_accounts_filings']==0).sum()}")
print(f"  Con 1+ accounts (cualquier tipo)        : {(summary_df['n_accounts_filings']>=1).sum()}")
print(f"  Con 2+ accounts (para tasas YoY)        : {(summary_df['n_accounts_filings']>=2).sum()}")
print(f"  Con doc_id en último accounts           : {(summary_df['n_with_doc_id']>=1).sum()}")
print(f"  Con doc_id en 2 últimos accounts        : {(summary_df['n_with_doc_id']>=2).sum()}")
print(f"  Con algún dormant accounts              : {summary_df['any_dormant'].sum()}")
print(f"  Con algún full accounts                 : {summary_df['any_full'].sum()}")

print(f"\n[3.4] Distribución temporal (años en manifest):")
if len(manifest_df) > 0:
    manifest_df["filing_year"] = pd.to_datetime(
        manifest_df["filing_date"], errors="coerce"
    ).dt.year
    year_counts = manifest_df["filing_year"].value_counts().sort_index(ascending=False).head(10)
    for y, n in year_counts.items():
        print(f"  {int(y) if pd.notna(y) else 'NaN'}: {n:,}")

print(f"\n[3.5] Tipos de accounts (último filing por firma):")
if len(manifest_df) > 0:
    latest_filings = manifest_df[manifest_df["recency_rank"] == 1]
    for col in ["is_full", "is_small", "is_micro", "is_abbreviated", "is_dormant"]:
        n = latest_filings[col].sum()
        print(f"  {col:20s}: {n:,} ({n/len(latest_filings):.1%})")

manifest_df.to_csv(OUT_MANIFEST, index=False)
summary_df.to_csv(OUT_SUMMARY, index=False)
print(f"\n→ {OUT_MANIFEST}")
print(f"→ {OUT_SUMMARY}")


section("4. RECOMENDACIÓN DE ESTRATEGIA DE DESCARGA")

if len(manifest_df) > 0:
    recent_2y = (
        pd.to_datetime(manifest_df["filing_date"], errors="coerce")
        > pd.Timestamp.now() - pd.Timedelta(days=730)
    ).sum()
    older = len(manifest_df) - recent_2y
    pct_recent = recent_2y / len(manifest_df)

    print(f"\n  Filings en últimos 2 años: {recent_2y:,} ({pct_recent:.1%})")
    print(f"  Filings más antiguos     : {older:,} ({1-pct_recent:.1%})")
    print()

    if pct_recent > 0.6:
        print("  → La mayoría de filings son recientes.")
        print("    Estrategia recomendada: HÍBRIDA")
        print("    - Bulk download (monthly archives) para últimos 24 meses")
        print("    - Document API selectivo para documentos antiguos")
    else:
        print("  → Filings dispersos temporalmente.")
        print("    Estrategia recomendada: DOCUMENT API")
        print("    Filings van demasiado atrás en el tiempo para que bulk sea eficiente.")

print()
