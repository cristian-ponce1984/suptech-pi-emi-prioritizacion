"""
diagnose_master_v5.py
======================
Diagnóstico del dataset_hito3.csv (export de master_v5) ajustado a las
columnas exactas del dataset del TFM SupTech.

USO:
    python diagnose_master_v5.py dataset_hito3.csv

Outputs:
    - Resumen en consola con breakdown por categoría
    - data/diagnostic_unmatched.csv: cada no-match clasificado
    - data/diagnostic_summary.csv: tabla resumen para informe TFM
    - data/sample_for_manual_review.csv: 30 casos para revisar a mano
"""

import sys
import re
from pathlib import Path

import pandas as pd

# ==============================================================================
# CLASIFICADOR DE FALLOS
# ==============================================================================

# Sufijos legales que indican entidad NO-UK
# Cada uno tiene comentario con su jurisdicción de origen
FOREIGN_LEGAL_SUFFIXES = {
    # Forma con espacio (lo más común al final del nombre)
    "sa", "sas", "sarl", "sàrl",      # Francia / Bélgica / Luxemburgo
    "gmbh", "ag", "kg", "ohg", "ug",   # Alemania / Austria / Suiza
    "bv", "nv",                        # Países Bajos / Bélgica
    "spa", "srl", "sapa",              # Italia
    "oy", "oyj",                       # Finlandia
    "ab", "asa",                       # Suecia / Noruega
    "as",                              # Dinamarca / Noruega
    "ou",                              # Estonia
    "uab", "ab.lt",                    # Lituania
    "sia",                             # Letonia
    "ehf", "hf",                       # Islandia
    "sl", "sa.",                       # España (algunas)
    "se",                              # Societas Europaea (UE)
    "dac",                             # Irlanda (Designated Activity Co)
    "clg",                             # Irlanda (Co Limited by Guarantee)
    "teoranta", "teo",                 # Irlanda (en gaélico)
    "ooo", "pao", "zao",               # Rusia
    "sp.z.o.o", "spzoo",               # Polonia
    "kft", "zrt", "nyrt",              # Hungría
    "as.",                             # checa/eslovaca
    "doo", "ad",                       # Serbia / Croacia / Eslovenia
    "kk", "yk",                        # Japón
    "pte", "pty",                      # Singapur / Australia
    "fzc", "fz-llc", "fzllc",          # Emiratos
    "cv",                              # Indonesia / Países Bajos
}

# Marcadores de branch o entidad extranjera con presencia UK
BRANCH_MARKERS = [
    "branch", "uk branch", "london branch",
    "subsidiary of", "representative office",
    "(spain)", "(germany)", "(france)", "(ireland)",
    "(netherlands)", "(luxembourg)", "(malta)", "(cyprus)",
]

# Palabras geográficas que sugieren origen no-UK
NON_UK_GEO = [
    "ireland", "irish", "dublin", "germany", "german", "berlin", "munich",
    "france", "french", "paris", "spain", "spanish", "madrid", "barcelona",
    "italy", "italian", "milan", "rome", "netherlands", "dutch", "amsterdam",
    "luxembourg", "malta", "lithuania", "estonia", "cyprus", "swiss",
    "switzerland", "sweden", "swedish", "denmark", "danish", "norway",
    "finland", "finnish", "poland", "polish", "portugal",
]


def classify_unmatched(row: pd.Series) -> str:
    """Clasifica una fila no-matched en una categoría accionable."""
    name = str(row.get("firm_name", "")).lower().strip()
    permissions = str(row.get("permissions_raw", "")).lower()
    status = str(row.get("ch_match_status", "")).lower()
    match_type = str(row.get("ch_match_type", "")).lower()

    if not name or name in ("nan", "none", ""):
        return "missing_firm_name"

    # Tokenizar el nombre (palabras alfabéticas)
    tokens = re.findall(r"[a-z]+", name)
    if not tokens:
        return "uncategorized_check_manually"

    # 1) Detección AGRESIVA de sufijos extranjeros
    #    Mirar los últimos 1, 2 y 3 tokens (DAC, UAB, GmbH, "Sp z o o", etc.)
    last_1 = tokens[-1] if len(tokens) >= 1 else ""
    last_2 = " ".join(tokens[-2:]) if len(tokens) >= 2 else ""
    last_3 = " ".join(tokens[-3:]) if len(tokens) >= 3 else ""

    if last_1 in FOREIGN_LEGAL_SUFFIXES:
        return "probable_foreign_entity"
    if last_2 in FOREIGN_LEGAL_SUFFIXES:
        return "probable_foreign_entity"
    if last_3 in FOREIGN_LEGAL_SUFFIXES:
        return "probable_foreign_entity"

    # Sufijos compuestos como "sp z o o" pueden estar como "spzoo" sin espacios
    name_stripped = re.sub(r"\s+", "", name)
    for suf in ("spzoo", "fzllc", "abllt"):
        if name_stripped.endswith(suf):
            return "probable_foreign_entity"

    # 2) Branches y representative offices
    if any(m in name for m in BRANCH_MARKERS):
        return "probable_branch"

    # 3) Marcadores geográficos explícitos de país no-UK
    if any(g in name for g in NON_UK_GEO):
        return "probable_foreign_entity"

    # 4) Confianza fuzzy borderline (info ya en el dataset)
    if "fuzzy" in match_type or "partial" in match_type:
        confidence = row.get("ch_match_confidence")
        try:
            conf_val = float(confidence)
            if conf_val < 0.85:
                return "low_confidence_fuzzy"
            else:
                return "needs_manual_review"
        except (TypeError, ValueError):
            return "needs_manual_review"

    # 5) Match status explícito
    if "ambig" in status or "multiple" in status:
        return "ambiguous_multiple_candidates"
    if "not_found" in status or "no match" in status or "not in ch" in status:
        # Cae aquí si no fue detectado como extranjero arriba
        # → es candidato a re-matching contra la API de CH
        pass

    # 6) Nombre con sufijo legal UK puro → probablemente está en CH y falló el match
    UK_SUFFIXES = {"limited", "ltd", "plc", "llp", "lp"}
    if last_1 in UK_SUFFIXES or last_2.endswith("limited") or last_2.endswith("ltd"):
        return "likely_uk_should_match"

    # 7) Resto: sin sufijo identificable, casos raros
    return "uncategorized_check_manually"


def _read_csv_robust(path: Path) -> pd.DataFrame:
    """
    Lee CSV intentando varios separadores y encodings.
    Prioriza ';' (típico Excel español) sobre ',' por la frecuencia de
    comas internas en columnas como permissions_raw o firm_name.
    """
    attempts = [
        # (separator, engine, encoding, on_bad_lines)
        (";", "c", "utf-8", "error"),
        (";", "c", "cp1252", "error"),
        (",", "python", "utf-8", "skip"),     # python engine tolera más
        ("\t", "c", "utf-8", "error"),
        (",", "python", "cp1252", "skip"),
    ]
    last_err = None
    for sep, engine, enc, bad in attempts:
        try:
            df = pd.read_csv(
                path,
                sep=sep,
                engine=engine,
                encoding=enc,
                on_bad_lines=bad,
                low_memory=False,
            )
            # Validar: si solo detectó 1 columna, probablemente el separador estaba mal
            if df.shape[1] < 2:
                continue
            print(f"[CSV leído con sep={sep!r}, encoding={enc}, "
                  f"engine={engine}: {df.shape[0]} filas x {df.shape[1]} columnas]")
            return df
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"No pude leer el CSV con ningún separador. Último error: {last_err}")


def diagnose(dataset_path: Path) -> None:
    print(f"\n{'='*70}")
    print(f"DIAGNÓSTICO DE {dataset_path.name}")
    print(f"{'='*70}\n")

    df = _read_csv_robust(dataset_path)

    # --- Stats generales ---
    total = len(df)

    # Inferir matched: usar match_flag si existe, si no ch_company_number
    if "match_flag" in df.columns:
        # match_flag puede ser bool, int (0/1), o string
        df["_matched"] = df["match_flag"].apply(
            lambda x: str(x).strip().lower() in ("true", "1", "1.0", "yes", "y", "matched")
            if pd.notna(x) else False
        )
    elif "ch_company_number" in df.columns:
        df["_matched"] = df["ch_company_number"].apply(
            lambda x: pd.notna(x) and str(x).strip() not in ("", "nan", "none", "0")
        )
    else:
        print("ERROR: no encuentro 'match_flag' ni 'ch_company_number'")
        return

    matched = int(df["_matched"].sum())
    print(f"Total entidades FCA       : {total:,}")
    print(f"Matched con CH            : {matched:,} ({matched/total:.1%})")
    print(f"NO Matched                : {total - matched:,} ({(total-matched)/total:.1%})\n")

    # --- Breakdown por license_type (si existe) ---
    if "license_type" in df.columns:
        print("--- Match rate por tipo de licencia ---")
        by_type = df.groupby("license_type").agg(
            total=("_matched", "size"),
            matched=("_matched", "sum"),
        )
        by_type["rate"] = (by_type["matched"] / by_type["total"]).map("{:.1%}".format)
        print(by_type.to_string())
        print()

    # --- Breakdown por ch_match_type (si existe) entre los matched ---
    if "ch_match_type" in df.columns:
        print("--- Tipo de match entre los matched ---")
        type_counts = df[df["_matched"]]["ch_match_type"].value_counts(dropna=False)
        print(type_counts.to_string())
        print()

    # --- Breakdown por ch_match_status (raw del dataset) ---
    if "ch_match_status" in df.columns:
        print("--- ch_match_status (raw del dataset) ---")
        status_counts = df["ch_match_status"].value_counts(dropna=False)
        print(status_counts.to_string())
        print()

    # --- CLASIFICACIÓN DE NO-MATCHES ---
    unmatched = df[~df["_matched"]].copy()
    if len(unmatched) == 0:
        print("No hay no-matches. ¡Match perfecto!")
        return

    print(f"\n{'='*70}")
    print(f"CLASIFICACIÓN DE LOS {len(unmatched):,} NO-MATCHES")
    print(f"{'='*70}\n")

    unmatched["failure_category"] = unmatched.apply(classify_unmatched, axis=1)

    breakdown = unmatched["failure_category"].value_counts()
    breakdown_pct = (breakdown / len(unmatched)).map("{:.1%}".format)

    summary = pd.DataFrame({
        "count": breakdown,
        "pct_of_unmatched": breakdown_pct,
        "pct_of_total": (breakdown / total).map("{:.1%}".format),
    })
    print(summary.to_string())
    print()

    # --- Ejemplos por categoría ---
    print(f"{'='*70}")
    print("EJEMPLOS POR CATEGORÍA (5 nombres por tipo)")
    print(f"{'='*70}\n")

    for cat, group in unmatched.groupby("failure_category"):
        print(f"--- {cat} ({len(group)} casos) ---")
        sample_cols = [c for c in ["firm_id", "firm_name", "license_type",
                                   "ch_match_status", "ch_match_type"]
                       if c in group.columns]
        print(group[sample_cols].head(5).to_string(index=False))
        print()

    # --- Outputs ---
    out_dir = dataset_path.parent / "data"
    out_dir.mkdir(exist_ok=True)

    # 1) CSV con cada no-match clasificado
    unmatched_out = out_dir / "diagnostic_unmatched.csv"
    keep_cols = [c for c in [
        "firm_id", "firm_name", "license_type", "register_status_raw",
        "permissions_raw", "match_flag", "ch_match_status", "ch_match_type",
        "ch_match_confidence", "ch_company_name", "failure_category",
    ] if c in unmatched.columns]
    unmatched[keep_cols].to_csv(unmatched_out, index=False)
    print(f"[OK] Guardado: {unmatched_out}")

    # 2) Tabla resumen para el informe TFM
    summary_out = out_dir / "diagnostic_summary.csv"
    summary_table = pd.DataFrame({
        "categoria": breakdown.index,
        "casos": breakdown.values,
        "pct_unmatched": (breakdown / len(unmatched)).round(3).values,
        "pct_total_universo": (breakdown / total).round(3).values,
    })
    summary_table.to_csv(summary_out, index=False)
    print(f"[OK] Guardado: {summary_out}")

    # 3) Sample para revisión manual: prioriza needs_manual_review y uncategorized
    review_cats = ["needs_manual_review", "uncategorized_check_manually",
                   "ambiguous_multiple_candidates", "low_confidence_fuzzy"]
    review = unmatched[unmatched["failure_category"].isin(review_cats)]
    if len(review) > 0:
        sample_size = min(30, len(review))
        review_sample = review.sample(sample_size, random_state=42)
        review_out = out_dir / "sample_for_manual_review.csv"
        review_sample[keep_cols].to_csv(review_out, index=False)
        print(f"[OK] Guardado: {review_out} ({sample_size} casos para revisar a mano)")

    # --- Lectura clave para el informe ---
    print(f"\n{'='*70}")
    print("LECTURA RÁPIDA")
    print(f"{'='*70}\n")

    foreign = breakdown.get("probable_foreign_entity", 0) + breakdown.get("probable_branch", 0)
    likely_uk = breakdown.get("likely_uk_should_match", 0)
    review_count = sum(breakdown.get(c, 0) for c in review_cats)
    other = (len(unmatched) - foreign - likely_uk - review_count
             - breakdown.get("missing_firm_name", 0))

    foreign_pct = foreign / total

    print(f"• Entidades NO-UK (extranjeras + branches)              : {foreign:,} "
          f"({foreign_pct:.1%} del universo total)")
    print(f"• UK con sufijo legal UK que NO matchearon (Limited/Ltd) : {likely_uk:,} "
          f"({likely_uk/total:.1%} del universo total)")
    print(f"• Necesitan revisión manual / fuzzy dudosos              : {review_count:,}")
    print(f"• Otros (nombres raros, sin sufijo, etc.)                : {other:,}")
    print()
    print(f"Match rate actual                  : {matched/total:.1%}")
    print()
    print("INTERPRETACIÓN:")
    if likely_uk > foreign:
        print(f"  → Hay {likely_uk:,} firmas con sufijo UK puro (Limited/Ltd/PLC) que")
        print(f"    NO matchearon. Estas DEBERÍAN estar en Companies House.")
        print(f"    El bulk file de CH tiene cobertura incompleta (no incluye")
        print(f"    empresas disueltas hace años, ni Trading/Previous Names).")
        print(f"  → RECOMENDACIÓN: re-matchear estas firmas contra la API de CH,")
        print(f"    que sí tiene cobertura completa. Probabilidad de subir el match")
        print(f"    rate del {matched/total:.1%} actual a >75% es alta.")
    else:
        print(f"  → La mayoría de no-matches ({foreign:,}) son entidades no-UK")
        print(f"    legítimas. El match rate actual está cerca del techo estructural.")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python diagnose_master_v5.py dataset_hito3.csv")
        sys.exit(1)
    diagnose(Path(sys.argv[1]))
