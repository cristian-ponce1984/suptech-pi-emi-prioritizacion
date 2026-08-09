"""
parse_ixbrl_facts.py
=====================
Extracción CRUDA de hechos iXBRL desde los documentos cacheados en
cache/ixbrl_docs/.

NO HACE LLAMADAS A LA API. Solo procesa archivos locales.

DISEÑO
------
Para cada documento iXBRL:
  1) Parsea el xhtml con BeautifulSoup
  2) Extrae todos los <ix:nonFraction> (valores numéricos XBRL)
  3) Para cada uno guarda:
       - tag_name      (ej: "uk-bus:NetAssets")
       - tag_local     (ej: "NetAssets" sin prefijo)
       - tag_prefix    (ej: "uk-bus")
       - value_raw     (texto original del tag)
       - value_numeric (número parseado: aplica sign, scale, decimals)
       - context_ref   (referencia al contexto: identifica el período)
       - unit_ref      (ej: "GBP", "shares")
       - scale         (ej: "3" = miles, "6" = millones)
       - sign          (1 o -1)
  4) Adicionalmente para cada documento se extraen los contextos
     (xbrli:context) con su periodo (instant o startDate/endDate) para
     poder distinguir año actual vs anterior.

OUTPUTS
-------
data/ixbrl_raw_facts.csv     - una fila por hecho XBRL (~100-500k filas)
data/ixbrl_contexts.csv      - una fila por contexto declarado (~5-20k filas)
data/ixbrl_tag_frequency.csv - frecuencia de cada tag en el corpus

USO
---
    python parse_ixbrl_facts.py

DEPENDENCIAS
------------
    pandas
    beautifulsoup4
    lxml (parser rápido para XML/XHTML)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm


# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

ROOT = Path(".")
DATA = ROOT / "data"
CACHE_DIR = ROOT / "cache" / "ixbrl_docs"

INPUT_MANIFEST = DATA / "ixbrl_manifest.csv"
INPUT_LOG = DATA / "ixbrl_download_log.csv"

OUT_FACTS = DATA / "ixbrl_raw_facts.csv"
OUT_CONTEXTS = DATA / "ixbrl_contexts.csv"
OUT_TAG_FREQ = DATA / "ixbrl_tag_frequency.csv"
OUT_DOC_SUMMARY = DATA / "ixbrl_doc_parsing_summary.csv"


def section(title: str) -> None:
    print(f"\n{'=' * 74}")
    print(f"  {title}")
    print(f"{'=' * 74}")


# ==============================================================================
# FUNCIONES DE PARSING
# ==============================================================================

def parse_numeric_value(text_raw: str, scale_str: str, sign_str: str,
                        format_str: str) -> float | None:
    """
    Convierte el texto crudo de un ix:nonFraction a un número.

    Reglas iXBRL:
    - text_raw es lo que aparece visible (ej: "1,234,567" o "(123)")
    - scale: si "3" → multiplicar por 10^3 (miles), si "6" → millones
    - sign: si "-" → invertir signo
    - format: define cómo está formateado el texto (comas, puntos, etc.)
    - paréntesis en text_raw indican negativo (convención contable UK)
    """
    if not text_raw or not text_raw.strip():
        return None

    txt = text_raw.strip()

    # Detectar negativo por paréntesis
    parens_negative = False
    if txt.startswith("(") and txt.endswith(")"):
        parens_negative = True
        txt = txt[1:-1].strip()

    # Eliminar comas (separador de miles UK/US) y espacios
    txt = txt.replace(",", "").replace(" ", "").replace("\u00a0", "")

    # Algunos textos vienen con guiones para "cero" o "no aplica"
    if txt in ("-", "—", ""):
        return None

    # Algunos formatos usan punto como decimal y otros coma; ya quitamos comas
    try:
        value = float(txt)
    except ValueError:
        return None

    # Aplicar scale (potencia de 10)
    try:
        scale = int(scale_str) if scale_str else 0
    except ValueError:
        scale = 0
    value = value * (10 ** scale)

    # Aplicar sign explícito
    if sign_str and sign_str.strip() == "-":
        value = -value

    # Aplicar paréntesis (negativo contable)
    if parens_negative:
        value = -value

    return value


def parse_context(context_elem) -> dict:
    """
    Extrae información de un <xbrli:context>.
    Devuelve dict con: id, instant (si es de fecha puntual),
    start_date, end_date (si es de periodo).
    """
    ctx_id = context_elem.get("id", "")
    period = context_elem.find(["xbrli:period", "period"])
    result = {"id": ctx_id, "instant": None, "start_date": None, "end_date": None}

    if period:
        instant = period.find(["xbrli:instant", "instant"])
        start = period.find(["xbrli:startdate", "startdate", "xbrli:startDate", "startDate"])
        end = period.find(["xbrli:enddate", "enddate", "xbrli:endDate", "endDate"])

        if instant:
            result["instant"] = instant.get_text(strip=True)
        if start:
            result["start_date"] = start.get_text(strip=True)
        if end:
            result["end_date"] = end.get_text(strip=True)

    return result


def parse_document(file_path: Path) -> tuple[list[dict], list[dict], dict]:
    """
    Parsea un documento iXBRL. Devuelve:
      - lista de hechos (ix:nonFraction)
      - lista de contextos
      - meta del documento (taxonomía detectada, etc.)
    """
    facts = []
    contexts = []
    meta = {
        "document_id": file_path.stem,
        "file_size_kb": file_path.stat().st_size / 1024,
        "n_facts": 0,
        "n_contexts": 0,
        "taxonomy": "unknown",
        "parse_error": "",
    }

    try:
        # Leer con UTF-8 (los iXBRL UK están en utf-8)
        content = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        meta["parse_error"] = f"read_error: {e}"
        return [], [], meta

    try:
        # lxml-xml es más rápido y respeta los prefijos de namespace
        soup = BeautifulSoup(content, "lxml-xml")
    except Exception:
        try:
            soup = BeautifulSoup(content, "lxml")
        except Exception as e:
            meta["parse_error"] = f"parse_error: {e}"
            return [], [], meta

    # Detectar taxonomía mirando los namespaces declarados en el root
    html_root = soup.find(["html", "xbrl", "xbrli:xbrl"])
    if html_root:
        attrs = " ".join(f"{k}={v}" for k, v in html_root.attrs.items()
                          if k.startswith("xmlns"))
        attrs_lower = attrs.lower()
        if "frs-102" in attrs_lower or "frs102" in attrs_lower:
            meta["taxonomy"] = "FRS-102"
        elif "frs-101" in attrs_lower or "frs101" in attrs_lower:
            meta["taxonomy"] = "FRS-101"
        elif "frs-105" in attrs_lower or "frs105" in attrs_lower:
            meta["taxonomy"] = "FRS-105"
        elif "ifrs" in attrs_lower:
            meta["taxonomy"] = "IFRS"
        elif "uk-gaap" in attrs_lower:
            meta["taxonomy"] = "UK-GAAP"

    # Extraer contextos (xbrli:context)
    for ctx in soup.find_all(["xbrli:context", "context"]):
        try:
            c = parse_context(ctx)
            c["document_id"] = meta["document_id"]
            contexts.append(c)
        except Exception:
            continue
    meta["n_contexts"] = len(contexts)

    # Extraer ix:nonFraction (los hechos numéricos)
    for elem in soup.find_all(["ix:nonfraction", "ix:nonFraction"]):
        try:
            name_attr = elem.get("name", "")
            if not name_attr:
                continue
            # name viene con prefijo, ej: "uk-bus:NetAssets"
            if ":" in name_attr:
                prefix, local = name_attr.split(":", 1)
            else:
                prefix, local = "", name_attr

            value_raw = elem.get_text(strip=True)
            scale = elem.get("scale", "0")
            sign = elem.get("sign", "")
            format_attr = elem.get("format", "")
            context_ref = elem.get("contextref") or elem.get("contextRef", "")
            unit_ref = elem.get("unitref") or elem.get("unitRef", "")
            decimals = elem.get("decimals", "")

            value_numeric = parse_numeric_value(value_raw, scale, sign, format_attr)

            facts.append({
                "document_id": meta["document_id"],
                "tag_name": name_attr,
                "tag_prefix": prefix,
                "tag_local": local,
                "value_raw": value_raw[:100],  # truncamos por seguridad
                "value_numeric": value_numeric,
                "context_ref": context_ref,
                "unit_ref": unit_ref,
                "scale": scale,
                "sign": sign,
                "decimals": decimals,
            })
        except Exception:
            continue
    meta["n_facts"] = len(facts)

    return facts, contexts, meta


# ==============================================================================
# 1. PREPARACIÓN
# ==============================================================================

def main():
    section("1. PREPARACIÓN")

    if not CACHE_DIR.exists():
        print(f"ERROR: no existe {CACHE_DIR}")
        sys.exit(1)

    # Identificar qué archivos parsear: los marcados como "ok" en el log de descargas
    print(f"\n[1.1] Cargando log de descargas...")
    if not INPUT_LOG.exists():
        print(f"⚠ No existe {INPUT_LOG}. Procesaremos todos los xhtml en cache/.")
        ok_doc_ids = None
    else:
        log_df = pd.read_csv(INPUT_LOG)
        ok_doc_ids = set(log_df[log_df["status"] == "ok"]["document_id"].astype(str))
        print(f"      Documentos marcados 'ok' en log: {len(ok_doc_ids):,}")

    # Encontrar los archivos en disco
    print(f"\n[1.2] Listando archivos en {CACHE_DIR}...")
    all_files = list(CACHE_DIR.glob("*.xhtml"))
    print(f"      Archivos xhtml en disco: {len(all_files):,}")

    # Filtrar
    if ok_doc_ids is not None:
        files_to_parse = [f for f in all_files if f.stem in ok_doc_ids]
    else:
        files_to_parse = all_files
    print(f"      A procesar              : {len(files_to_parse):,}")


    # ==============================================================================
    # 2. PARSING
    # ==============================================================================

    section("2. PARSING")

    all_facts = []
    all_contexts = []
    doc_summaries = []
    tag_counter = Counter()
    taxonomy_counter = Counter()

    errors = 0
    for fp in tqdm(files_to_parse, desc="Parseando iXBRL"):
        facts, contexts, meta = parse_document(fp)

        if meta["parse_error"]:
            errors += 1

        all_facts.extend(facts)
        all_contexts.extend(contexts)
        doc_summaries.append(meta)
        taxonomy_counter[meta["taxonomy"]] += 1

        # Contar frecuencia de tags
        for f in facts:
            tag_counter[f["tag_name"]] += 1

    print(f"\n      Docs procesados: {len(files_to_parse):,}")
    print(f"      Errores parsing: {errors}")
    print(f"      Facts extraídos: {len(all_facts):,}")
    print(f"      Contextos      : {len(all_contexts):,}")


    # ==============================================================================
    # 3. RESUMEN POR TAXONOMÍA
    # ==============================================================================

    section("3. RESUMEN POR TAXONOMÍA")

    print()
    for tax, n in sorted(taxonomy_counter.items(), key=lambda x: -x[1]):
        print(f"  {tax:15s}: {n:>5,} docs ({n/len(files_to_parse):.1%})")


    # ==============================================================================
    # 4. RESUMEN POR DOCUMENTO
    # ==============================================================================

    section("4. RESUMEN DE PARSING POR DOCUMENTO")

    doc_df = pd.DataFrame(doc_summaries)
    print(f"\n  Facts por documento (estadísticas):")
    print(doc_df["n_facts"].describe().round(1).to_string())
    print(f"\n  Contextos por documento (estadísticas):")
    print(doc_df["n_contexts"].describe().round(1).to_string())

    # Documentos con 0 facts: anómalos
    zero_facts = (doc_df["n_facts"] == 0).sum()
    if zero_facts > 0:
        print(f"\n  ⚠ Docs con 0 facts: {zero_facts}")


    # ==============================================================================
    # 5. TAGS MÁS FRECUENTES (top 50)
    # ==============================================================================

    section("5. TOP 50 TAGS MÁS FRECUENTES")

    tag_freq_df = pd.DataFrame(
        tag_counter.most_common(),
        columns=["tag_name", "frequency"]
    )
    tag_freq_df["pct_of_total_facts"] = (
        tag_freq_df["frequency"] / tag_freq_df["frequency"].sum() * 100
    ).round(2)
    tag_freq_df["pct_of_docs"] = (
        tag_freq_df["frequency"] / len(files_to_parse) * 100
    ).round(1)

    print(f"\n  Tags únicos: {len(tag_counter):,}")
    print(f"\n  Top 50:")
    print(tag_freq_df.head(50).to_string(index=False))


    # ==============================================================================
    # 6. EXPORTACIÓN
    # ==============================================================================

    section("6. EXPORTACIÓN")

    facts_df = pd.DataFrame(all_facts)
    contexts_df = pd.DataFrame(all_contexts)

    print(f"\n[6.1] Exportando ixbrl_raw_facts.csv...")
    facts_df.to_csv(OUT_FACTS, index=False)
    print(f"      {len(facts_df):,} filas → {OUT_FACTS}")

    print(f"\n[6.2] Exportando ixbrl_contexts.csv...")
    contexts_df.to_csv(OUT_CONTEXTS, index=False)
    print(f"      {len(contexts_df):,} filas → {OUT_CONTEXTS}")

    print(f"\n[6.3] Exportando ixbrl_tag_frequency.csv...")
    tag_freq_df.to_csv(OUT_TAG_FREQ, index=False)
    print(f"      {len(tag_freq_df):,} filas → {OUT_TAG_FREQ}")

    print(f"\n[6.4] Exportando ixbrl_doc_parsing_summary.csv...")
    doc_df.to_csv(OUT_DOC_SUMMARY, index=False)
    print(f"      {len(doc_df):,} filas → {OUT_DOC_SUMMARY}")


    # ==============================================================================
    # 7. CIERRE
    # ==============================================================================

    section("RESUMEN")

    print(f"""
    Documentos procesados : {len(files_to_parse):,}
    Facts XBRL extraídos  : {len(facts_df):,}
    Contextos extraídos   : {len(contexts_df):,}
    Tags únicos           : {len(tag_counter):,}

    Outputs en data/:
      ✓ ixbrl_raw_facts.csv
      ✓ ixbrl_contexts.csv
      ✓ ixbrl_tag_frequency.csv
      ✓ ixbrl_doc_parsing_summary.csv

    Próximo paso: revisar ixbrl_tag_frequency.csv (top 50 tags) y construir
    el diccionario de mapeo para Script B (build_financial_features.py).
    """)


if __name__ == "__main__":
    main()
