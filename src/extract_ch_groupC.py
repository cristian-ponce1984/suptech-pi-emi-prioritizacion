"""
extract_ch_groupC.py
======================
Extracción del Grupo C: officers, PSCs y filing history para los 2.889
matches confirmados de Companies House.

DISEÑO
------
- Itera sobre las firmas matched=True del dataset_step1.csv.
- Tres endpoints por firma:
    /company/{number}/officers
    /company/{number}/persons-with-significant-control
    /company/{number}/filing-history
- Caché agresivo en disco (3 directorios nuevos en cache/).
- Una sola pasada, robusto a interrupciones.

OUTPUTS
-------
- data/ch_officers_features.csv  - una fila por FRN matched
- data/ch_pscs_features.csv      - una fila por FRN matched
- data/ch_filings_features.csv   - una fila por FRN matched

VARIABLES CONSTRUIDAS
---------------------
Officers:
  - director_count, total_officers
  - director_changes (3 años)
  - nationality_diversity
  - secretary_count

PSCs:
  - psc_count
  - psc_concentration (% control de los top 3)

Filings:
  - total_filings
  - accounts_filings_count
  - late_filings_count
  - filing_date_last_accounts
  - accounts_overdue_days (vs deadline si está disponible)

CONFIGURACIÓN
-------------
Requiere CH_API_KEY en .env (la misma del step1).

USO
---
    python extract_ch_groupC.py extract       # extracción + cache
    python extract_ch_groupC.py build         # construye features desde cache
    python extract_ch_groupC.py all           # ambos

Autor: Cristián Ponce — TFM MUFIB 2025-26
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

CH_API_KEY = os.getenv("CH_API_KEY", "")
CH_BASE = "https://api.company-information.service.gov.uk"

ROOT = Path(".")
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
for sub in ("ch_officers", "ch_pscs", "ch_filings"):
    (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

INPUT_DATASET = DATA_DIR / "dataset_step1.csv"
OUT_OFFICERS = DATA_DIR / "ch_officers_features.csv"
OUT_PSCS = DATA_DIR / "ch_pscs_features.csv"
OUT_FILINGS = DATA_DIR / "ch_filings_features.csv"

# Rate limiting (igual que step1)
CH_REQUESTS_PER_5MIN = 550

# Fecha de corte (consistente con step1)
CUTOFF_DATE = pd.Timestamp("2026-04-25")
DIRECTOR_CHANGES_WINDOW_YEARS = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline_groupC.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("pipeline")


# ==============================================================================
# CLIENTE CH (paginado)
# ==============================================================================

class CHClient:
    def __init__(self):
        if not CH_API_KEY:
            raise RuntimeError("Configura CH_API_KEY en .env")
        self.s = requests.Session()
        self.s.auth = (CH_API_KEY, "")
        self._req_times: list[float] = []

    def _throttle(self):
        now = time.time()
        self._req_times = [t for t in self._req_times if t > now - 300]
        if len(self._req_times) >= CH_REQUESTS_PER_5MIN:
            wait = 300 - (now - self._req_times[0]) + 1
            log.info(f"CH rate limit: durmiendo {wait:.0f}s")
            time.sleep(max(wait, 1))
        self._req_times.append(time.time())

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        self._throttle()
        for attempt in range(3):
            try:
                r = self.s.get(f"{CH_BASE}{path}", params=params, timeout=30)
                if r.status_code == 404:
                    return {}
                if r.status_code == 429:
                    log.warning("CH 429: durmiendo 60s")
                    time.sleep(60)
                    continue
                r.raise_for_status()
                return r.json()
            except requests.RequestException as e:
                log.warning(f"CH reintento {attempt+1}/3 {path}: {e}")
                time.sleep(2 ** attempt)
        return {}

    def get_all_pages(self, path: str, items_per_page: int = 100, max_pages: int = 20) -> list[dict]:
        """Pagina automáticamente. Para filings que pueden tener cientos de items."""
        all_items = []
        for page in range(max_pages):
            start_index = page * items_per_page
            data = self._get(path, params={"items_per_page": items_per_page,
                                            "start_index": start_index})
            if not data:
                break
            items = data.get("items", []) or []
            if not items:
                break
            all_items.extend(items)
            total = data.get("total_count") or data.get("total_results") or 0
            if len(all_items) >= total or len(items) < items_per_page:
                break
        return all_items

    # ---- Endpoints con caché ----
    def officers(self, number: str) -> dict:
        cached = cache_get("ch_officers", number)
        if cached is not None:
            return cached
        # Officers no suele tener más de 100, una página basta
        data = self._get(f"/company/{number}/officers",
                          params={"items_per_page": 100})
        if data:
            cache_put("ch_officers", number, data)
        return data

    def pscs(self, number: str) -> dict:
        cached = cache_get("ch_pscs", number)
        if cached is not None:
            return cached
        data = self._get(f"/company/{number}/persons-with-significant-control",
                          params={"items_per_page": 100})
        if data:
            cache_put("ch_pscs", number, data)
        return data

    def filings(self, number: str) -> dict:
        """Filing history puede ser larga: paginamos hasta 5 páginas (500 filings)."""
        cached = cache_get("ch_filings", number)
        if cached is not None:
            return cached
        items = self.get_all_pages(f"/company/{number}/filing-history",
                                    items_per_page=100, max_pages=5)
        data = {"items": items, "total_count": len(items)}
        cache_put("ch_filings", number, data)
        return data


# ==============================================================================
# CACHÉ
# ==============================================================================

def cache_get(category: str, key: str) -> Optional[dict]:
    p = CACHE_DIR / category / f"{key}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def cache_put(category: str, key: str, data: dict) -> None:
    p = CACHE_DIR / category / f"{key}.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ==============================================================================
# EXTRACCIÓN
# ==============================================================================

def run_extract():
    """Llena la caché para los 3 endpoints sobre todas las firmas matched."""
    if not INPUT_DATASET.exists():
        raise FileNotFoundError(f"Falta {INPUT_DATASET}")

    df = pd.read_csv(INPUT_DATASET, low_memory=False)
    matched = df[df["matched"] == True].copy()
    log.info(f"Firmas matched a procesar: {len(matched):,}")

    ch = CHClient()
    skipped = 0
    for _, row in tqdm(matched.iterrows(), total=len(matched), desc="GrupoC extract"):
        cn = str(row["ch_company_number"]).strip()
        if not cn or cn in ("nan", "None"):
            skipped += 1
            continue
        # Padding a 8 dígitos (CH usa ese formato)
        if cn.isdigit() and len(cn) < 8:
            cn = cn.zfill(8)
        # Las tres llamadas (cacheadas)
        ch.officers(cn)
        ch.pscs(cn)
        ch.filings(cn)

    log.info(f"Extracción completada. Skipped (sin company_number): {skipped}")


# ==============================================================================
# CONSTRUCCIÓN DE FEATURES
# ==============================================================================

def _parse_date(s) -> Optional[pd.Timestamp]:
    if not s:
        return None
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return None


def derive_officers_features(officers_data: dict) -> dict:
    """Variables a nivel de firma desde el bloque officers."""
    items = officers_data.get("items", []) or []

    total_officers = len(items)
    director_active = 0
    director_total_historic = 0
    secretary_count = 0
    nationalities = set()
    director_changes = 0
    window_start = CUTOFF_DATE - pd.Timedelta(days=365 * DIRECTOR_CHANGES_WINDOW_YEARS)

    for item in items:
        role = (item.get("officer_role") or "").lower()
        is_director = "director" in role
        is_secretary = "secretary" in role
        resigned_on = _parse_date(item.get("resigned_on"))
        appointed_on = _parse_date(item.get("appointed_on"))

        if is_director:
            director_total_historic += 1
            if resigned_on is None:
                director_active += 1
        if is_secretary and resigned_on is None:
            secretary_count += 1

        nat = item.get("nationality")
        if nat and resigned_on is None:  # solo officers activos
            for n in str(nat).split(","):
                n = n.strip().lower()
                if n:
                    nationalities.add(n)

        # Cambios en la ventana
        if appointed_on is not None and appointed_on >= window_start:
            director_changes += 1
        if resigned_on is not None and resigned_on >= window_start:
            director_changes += 1

    return {
        "director_count": director_active,
        "director_total_historic": director_total_historic,
        "total_officers": total_officers,
        "secretary_count": secretary_count,
        "director_changes_3y": director_changes,
        "nationality_diversity": len(nationalities),
    }


def derive_pscs_features(pscs_data: dict) -> dict:
    """Variables del bloque PSCs."""
    items = pscs_data.get("items", []) or []

    psc_count = 0
    control_percentages = []

    for item in items:
        # Algunos PSCs tienen "ceased_on" → no contar
        if item.get("ceased_on"):
            continue
        kind = (item.get("kind") or "").lower()
        if "statement" in kind:
            # PSC statements son notas, no PSCs reales
            continue
        psc_count += 1

        # Extraer porcentaje declarado de control
        # natures_of_control es una lista de strings tipo "ownership-of-shares-75-to-100-percent"
        natures = item.get("natures_of_control", []) or []
        pct = _parse_control_nature(natures)
        if pct is not None:
            control_percentages.append(pct)

    # PSC concentration: suma del control de los top 3
    control_percentages.sort(reverse=True)
    top3_control = sum(control_percentages[:3]) if control_percentages else 0
    # Normalizar (top3 puede ser >100 si hay solapamientos declarativos)
    top3_control = min(top3_control, 100.0)

    return {
        "psc_count": psc_count,
        "psc_top3_control_pct": round(top3_control, 2),
    }


def _parse_control_nature(natures: list) -> Optional[float]:
    """Convierte 'ownership-of-shares-75-to-100-percent' → 87.5 (midpoint).
    Devuelve None si no se puede parsear."""
    for n in natures:
        n = str(n).lower()
        if "75-to-100" in n:
            return 87.5
        if "50-to-75" in n:
            return 62.5
        if "25-to-50" in n:
            return 37.5
        # Algunas firmas declaran solo % bajos
        if "less-than-25" in n or "0-to-25" in n:
            return 12.5
    return None


def derive_filings_features(filings_data: dict) -> dict:
    """Variables del bloque filing history."""
    items = filings_data.get("items", []) or []

    total_filings = len(items)
    accounts_count = 0
    late_filings = 0
    last_accounts_date = None

    for item in items:
        category = (item.get("category") or "").lower()
        date = _parse_date(item.get("date"))

        if category == "accounts":
            accounts_count += 1
            if date and (last_accounts_date is None or date > last_accounts_date):
                last_accounts_date = date

        # Detección de filings tardíos.
        # CRÍTICO: en filing-history el campo correcto es `made_up_date`
        # (NO `made_up_to` que es del endpoint de company profile).
        # Fallback a action_date que también CH usa.
        descr_values = item.get("description_values", {}) or {}
        period_end = (
            descr_values.get("made_up_date")
            or descr_values.get("made_up_to")
            or item.get("action_date")
        )
        period_end_dt = _parse_date(period_end) if period_end else None

        # Threshold: 9 meses para small companies (la mayoría de PI/EMI).
        # Aplicar solo a accounts: presentaciones tardías de otros tipos
        # (confirmation statements, etc.) tienen lógica regulatoria distinta.
        if category == "accounts" and period_end_dt and date:
            if (date - period_end_dt).days > 9 * 30:
                late_filings += 1

    return {
        "total_filings": total_filings,
        "accounts_filings_count": accounts_count,
        "late_filings_count": late_filings,
        "filing_date_last_accounts": (
            last_accounts_date.strftime("%Y-%m-%d") if last_accounts_date else ""
        ),
    }


def run_build():
    """Lee la caché y construye los CSVs de features."""
    df = pd.read_csv(INPUT_DATASET, low_memory=False)
    matched = df[df["matched"] == True].copy()

    officers_rows = []
    pscs_rows = []
    filings_rows = []
    skipped = 0

    for _, row in tqdm(matched.iterrows(), total=len(matched), desc="GrupoC build"):
        frn = row["frn"]
        cn = str(row["ch_company_number"]).strip()
        if not cn or cn in ("nan", "None"):
            skipped += 1
            continue
        if cn.isdigit() and len(cn) < 8:
            cn = cn.zfill(8)

        # Officers
        off_data = cache_get("ch_officers", cn) or {}
        off_features = derive_officers_features(off_data)
        off_features["frn"] = frn
        off_features["ch_company_number"] = cn
        officers_rows.append(off_features)

        # PSCs
        psc_data = cache_get("ch_pscs", cn) or {}
        psc_features = derive_pscs_features(psc_data)
        psc_features["frn"] = frn
        psc_features["ch_company_number"] = cn
        pscs_rows.append(psc_features)

        # Filings
        fil_data = cache_get("ch_filings", cn) or {}
        fil_features = derive_filings_features(fil_data)
        fil_features["frn"] = frn
        fil_features["ch_company_number"] = cn
        filings_rows.append(fil_features)

    officers_df = pd.DataFrame(officers_rows)
    pscs_df = pd.DataFrame(pscs_rows)
    filings_df = pd.DataFrame(filings_rows)

    # Reordenar columnas (frn primero)
    def reorder(df_: pd.DataFrame) -> pd.DataFrame:
        cols = ["frn", "ch_company_number"] + [c for c in df_.columns
                                                 if c not in ("frn", "ch_company_number")]
        return df_[cols]

    officers_df = reorder(officers_df)
    pscs_df = reorder(pscs_df)
    filings_df = reorder(filings_df)

    officers_df.to_csv(OUT_OFFICERS, index=False)
    pscs_df.to_csv(OUT_PSCS, index=False)
    filings_df.to_csv(OUT_FILINGS, index=False)

    # Resumen
    log.info(f"\n=== RESUMEN OFFICERS ===")
    log.info(f"Firmas procesadas: {len(officers_df)}")
    log.info("\nDistribución director_count:")
    log.info(officers_df["director_count"].describe().to_string())
    log.info("\nDistribución nationality_diversity:")
    log.info(officers_df["nationality_diversity"].describe().to_string())
    log.info("\nDistribución director_changes_3y:")
    log.info(officers_df["director_changes_3y"].describe().to_string())

    log.info(f"\n=== RESUMEN PSCs ===")
    log.info(f"Firmas con al menos un PSC: {(pscs_df['psc_count'] > 0).sum()}")
    log.info("\nDistribución psc_count:")
    log.info(pscs_df["psc_count"].describe().to_string())
    log.info("\nDistribución psc_top3_control_pct:")
    log.info(pscs_df["psc_top3_control_pct"].describe().to_string())

    log.info(f"\n=== RESUMEN FILINGS ===")
    log.info("\nDistribución total_filings:")
    log.info(filings_df["total_filings"].describe().to_string())
    log.info("\nDistribución accounts_filings_count:")
    log.info(filings_df["accounts_filings_count"].describe().to_string())
    log.info("\nDistribución late_filings_count:")
    log.info(filings_df["late_filings_count"].describe().to_string())

    log.info(f"\nGuardados:")
    log.info(f"  {OUT_OFFICERS}")
    log.info(f"  {OUT_PSCS}")
    log.info(f"  {OUT_FILINGS}")
    if skipped:
        log.warning(f"\nSkipped (sin company_number): {skipped}")


# ==============================================================================
# CLI
# ==============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract", "build", "all"])
    args = p.parse_args()

    if args.command in ("extract", "all"):
        run_extract()

    if args.command in ("build", "all"):
        run_build()


if __name__ == "__main__":
    main()
