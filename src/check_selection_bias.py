"""
check_selection_bias.py
========================
Verifica si hay sesgo de selección en la submuestra matched.

Pregunta clave: ¿la tasa de Y_event=1 es la misma en
                el universo completo que en la submuestra matched?

Si es muy diferente, el modelo entrenado solo en matched
está modelando una población distinta de la que crees.

USO:
    python check_selection_bias.py dataset_hito3.csv
"""

import sys
from pathlib import Path
import pandas as pd


def _read_csv_robust(path):
    for sep, eng, enc, bad in [
        (";", "c", "utf-8", "error"),
        (";", "c", "cp1252", "error"),
        (",", "python", "utf-8", "skip"),
        ("\t", "c", "utf-8", "error"),
    ]:
        try:
            df = pd.read_csv(path, sep=sep, engine=eng, encoding=enc,
                             on_bad_lines=bad, low_memory=False)
            if df.shape[1] >= 2:
                return df
        except Exception:
            continue
    raise RuntimeError("No pude leer el CSV")


def check_bias(path: Path):
    df = _read_csv_robust(path)
    total = len(df)

    # Inferir matched
    if "match_flag" in df.columns:
        df["_matched"] = df["match_flag"].apply(
            lambda x: str(x).strip().lower() in ("true", "1", "1.0", "yes")
            if pd.notna(x) else False
        )
    else:
        df["_matched"] = df["ch_company_number"].apply(
            lambda x: pd.notna(x) and str(x).strip() not in ("", "nan", "0")
        )

    # Variables Y a evaluar (las tres versiones que tienes)
    y_vars = [c for c in ["Y_event", "Y_event_v2", "Y_revoked"] if c in df.columns]
    if not y_vars:
        print("No encuentro columnas Y_event, Y_event_v2 ni Y_revoked")
        return

    matched = df[df["_matched"]]
    unmatched = df[~df["_matched"]]

    print(f"\n{'='*72}")
    print(f"VERIFICACIÓN DE SESGO DE SELECCIÓN")
    print(f"{'='*72}\n")
    print(f"Total universo : {total:>5,}")
    print(f"Matched        : {len(matched):>5,} ({len(matched)/total:.1%})")
    print(f"Unmatched      : {len(unmatched):>5,} ({len(unmatched)/total:.1%})\n")

    print(f"{'Variable Y':<14} | {'Total':>6} | {'Matched':>9} | {'Unmatched':>11} | "
          f"{'Ratio U/M':>10} | Veredicto")
    print("-" * 95)

    for y in y_vars:
        # Convertir a numérico de forma segura
        df[y] = pd.to_numeric(df[y], errors="coerce")
        total_rate = df[y].mean()
        matched_rate = matched[y].mean()
        unmatched_rate = unmatched[y].mean()
        n_total = int(df[y].sum()) if df[y].notna().any() else 0
        n_matched = int(matched[y].sum()) if matched[y].notna().any() else 0
        n_unmatched = int(unmatched[y].sum()) if unmatched[y].notna().any() else 0

        if matched_rate and matched_rate > 0:
            ratio = unmatched_rate / matched_rate
        else:
            ratio = float("inf") if unmatched_rate > 0 else 1.0

        if ratio > 3:
            verdict = "SEVERO  ← sesgo alto"
        elif ratio > 1.8:
            verdict = "Moderado"
        elif ratio > 1.3:
            verdict = "Leve"
        else:
            verdict = "Bajo / ninguno"

        print(f"{y:<14} | {n_total:>6} | {n_matched:>9} | {n_unmatched:>11} | "
              f"{ratio:>9.2f}x | {verdict}")
        print(f"{'  rate':<14} | {total_rate:>5.1%} | {matched_rate:>8.1%} | "
              f"{unmatched_rate:>10.1%} |")

    print()
    print("="*72)
    print("INTERPRETACIÓN")
    print("="*72)
    y_main = y_vars[0]
    df[y_main] = pd.to_numeric(df[y_main], errors="coerce")
    n_total = int(df[y_main].sum())
    n_matched = int(matched[y_main].sum())
    pct_in_matched = n_matched / n_total if n_total else 0
    print(f"\nDe los {n_total} eventos {y_main} en el UNIVERSO COMPLETO:")
    print(f"  - {n_matched} ({pct_in_matched:.0%}) están en tu submuestra matched.")
    print(f"  - {n_total - n_matched} ({1-pct_in_matched:.0%}) están FUERA, "
          f"en las firmas que no matcheaste.\n")

    if pct_in_matched < 0.5:
        print("⚠ ALERTA: más de la mitad de los eventos están fuera de tu modelo.")
        print("  Tu Logit/RF está aprendiendo de un universo donde Y=1 está")
        print("  subrepresentado. Las predicciones no son extrapolables al")
        print("  universo PI/EMI completo.")
        print("  → Re-matching contra la API de CH es PRIORITARIO antes")
        print("    de cualquier otra mejora del modelo.")
    elif pct_in_matched < 0.7:
        print("⚠ Sesgo moderado. Conviene re-matchear pero no es bloqueante.")
    else:
        print("✓ La mayor parte de los eventos están en tu submuestra.")
        print("  El sesgo es manejable pero conviene cuantificarlo en el TFM.")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python check_selection_bias.py dataset_hito3.csv")
        sys.exit(1)
    check_bias(Path(sys.argv[1]))
