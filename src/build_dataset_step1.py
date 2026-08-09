"""
build_dataset_step1.py
========================
Pipeline de RECONSTRUCCIÓN del dataset base FCA + Companies House.

Diseño acordado:
  1) Lee los 4 CSVs descargados manualmente del FCA Data Downloads:
       - firms_psd_permissions.csv      (universo PI)
       - firms_emoney.csv               (universo EMI)
       - psd_permissions_by_firm.csv    (granularidad de permisos PI)
       - emoney_permissions_by_firm.csv (granularidad de permisos EMI)
  2) Enriquece cada FRN vía API FCA: postcode, trading names, previous names.
  3) Matching FCA → Companies House en cascada:
       N1: nombre normalizado exacto (cualquiera de legal/trading/previous)
       N2: fuzzy ≥95 + postcode coincide
       N3: fuzzy ≥95 sin postcode (flag de revisión)
       borderline (fuzzy 85-94) → no match, pero queda listado
  4) Y_event híbrido (3 versiones):
       y_revoked     : FCA status contiene "Revoked"
       y_event       : revoked OR (cancelled AND CH en distress)   ← PRINCIPAL
       y_exit_broad  : revoked OR cancelled (cualquier salida)
  5) Caché agresivo en disco. Re-ejecutar = casi instantáneo desde caché.
  6) Trazabilidad: match_audit.csv + match_log.jsonl.

USO:
    python build_dataset_step1.py extract-fca   # 1 sola vez (~30 min, primera vuelta)
    python build_dataset_step1.py match         # cascada FCA → CH (~2-3h primera vez)
    python build_dataset_step1.py enrich        # detalles CH de los matched (~1h)
    python build_dataset_step1.py build         # consolida dataset_step1.csv (rápido)
    python build_dataset_step1.py all           # todo en secuencia

Estructura de carpetas esperada:
    Resultados/
    ├── build_dataset_step1.py
    ├── .env
    └── data/
        └── fca_raw/
            ├── firms_psd_permissions.csv
            ├── firms_emoney.csv
            ├── psd_permissions_by_firm.csv
            └── emoney_permissions_by_firm.csv

Autor: Cristián Ponce — TFM MUFIB 2025-26
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Iterable

import pandas as pd
import requests
from rapidfuzz import fuzz
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

FCA_EMAIL = os.getenv("FCA_EMAIL", "")
FCA_API_KEY = os.getenv("FCA_API_KEY", "")
CH_API_KEY = os.getenv("CH_API_KEY", "")

FCA_BASE = "https://register.fca.org.uk/services/V0.1"
CH_BASE = "https://api.company-information.service.gov.uk"

ROOT = Path(".")
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
RAW_DIR = DATA_DIR / "fca_raw"
CACHE_DIR = ROOT / "cache"
for sub in ("fca_names", "fca_address", "ch_search", "ch_company"):
    (CACHE_DIR / sub).mkdir(parents=True, exist_ok=True)

# Inputs FCA
F_PSD_FIRMS = RAW_DIR / "firms_psd_permissions.csv"
F_EMI_FIRMS = RAW_DIR / "firms_emoney.csv"
F_PSD_PERMS = RAW_DIR / "psd_permissions_by_firm.csv"
F_EMI_PERMS = RAW_DIR / "emoney_permissions_by_firm.csv"

# Outputs intermedios
FCA_UNIVERSE = DATA_DIR / "fca_universe.csv"
FCA_ENRICHED = DATA_DIR / "fca_enriched.csv"
MATCHES = DATA_DIR / "matches.csv"
DATASET_OUT = DATA_DIR / "dataset_step1.csv"
AUDIT_OUT = DATA_DIR / "match_audit.csv"
LOG_OUT = DATA_DIR / "match_log.jsonl"

# Umbrales
FUZZY_TIER2 = 95
FUZZY_REVIEW = 85
CH_REQUESTS_PER_5MIN = 550  # margen sobre 600
FCA_DELAY = 0.25

CH_DISTRESS_STATUSES = {
    "dissolved", "liquidation", "administration", "receivership",
    "voluntary-arrangement", "insolvency-proceedings",
    "converted-closed", "petition-to-restore-dissolved",
}

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("pipeline")


# ==============================================================================
# NORMALIZACIÓN
# ==============================================================================

LEGAL_SUFFIXES_UK = [
    "public limited company", "limited liability partnership",
    "private unlimited company",
    "limited", "ltd", "plc", "llp", "lp", "llc", "inc",
    "incorporated", "corporation", "corp",
    "group", "holdings", "holding",
    "uk", "(uk)", "europe", "(europe)",
]
STOPWORDS = {"the", "and", "&", "of", "for", ""}


def normalize_name(name: str) -> str:
    if not name or not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    changed = True
    while changed:
        changed = False
        for suf in LEGAL_SUFFIXES_UK:
            pattern = rf"(^|\s){re.escape(suf)}(\s|$)"
            new_s = re.sub(pattern, " ", s).strip()
            if new_s != s:
                s = re.sub(r"\s+", " ", new_s).strip()
                changed = True
    tokens = [t for t in s.split() if t not in STOPWORDS]
    return " ".join(tokens)


def normalize_postcode(pc) -> str:
    if not pc or not isinstance(pc, str):
        return ""
    return re.sub(r"\s+", "", pc.upper())


def hash_query(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:16]


# ==============================================================================
# CACHE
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
# CLIENTES API
# ==============================================================================

class FCAClient:
    def __init__(self):
        if not FCA_EMAIL or not FCA_API_KEY:
            raise RuntimeError("Configura FCA_EMAIL y FCA_API_KEY en .env")
        self.s = requests.Session()
        self.s.headers.update({
            "Accept": "application/json",
            "X-Auth-Email": FCA_EMAIL,
            "X-Auth-Key": FCA_API_KEY,
        })

    def _get(self, path: str) -> dict:
        for attempt in range(3):
            try:
                r = self.s.get(f"{FCA_BASE}{path}", timeout=30)
                r.raise_for_status()
                time.sleep(FCA_DELAY)
                return r.json()
            except requests.RequestException as e:
                log.warning(f"FCA reintento {attempt+1}/3 {path}: {e}")
                time.sleep(2 ** attempt)
        return {}

    def names(self, frn: str) -> dict:
        cached = cache_get("fca_names", frn)
        if cached is not None:
            return cached
        data = self._get(f"/Firm/{frn}/Names")
        cache_put("fca_names", frn, data)
        return data

    def address(self, frn: str) -> dict:
        cached = cache_get("fca_address", frn)
        if cached is not None:
            return cached
        data = self._get(f"/Firm/{frn}/Address")
        cache_put("fca_address", frn, data)
        return data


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

    def search(self, name: str) -> list[dict]:
        if not name:
            return []
        key = hash_query(name.lower().strip())
        cached = cache_get("ch_search", key)
        if cached is not None:
            return cached.get("items", [])
        data = self._get("/search/companies", params={"q": name, "items_per_page": 20})
        cache_put("ch_search", key, data)
        return data.get("items", [])

    def company(self, number: str) -> dict:
        if not number:
            return {}
        cached = cache_get("ch_company", number)
        if cached is not None:
            return cached
        data = self._get(f"/company/{number}")
        cache_put("ch_company", number, data)
        return data


# ==============================================================================
# FASE 1: LECTURA DE CSVs FCA → UNIVERSO BASE
# ==============================================================================

def _read_fca_csv(path: Path) -> pd.DataFrame:
    """Lee un CSV del FCA. Maneja el header informativo de la columna F
    (e.g. 'Data listed here is as at the close of business on: 2026-04-25')."""
    df = pd.read_csv(path, low_memory=False, encoding="utf-8")
    # Eliminar columnas con header tipo "Data listed here is as at..."
    df = df.loc[:, ~df.columns.str.contains("Data listed here", case=False, na=False)]
    return df


def build_fca_universe() -> pd.DataFrame:
    """Lee los 4 CSVs y construye el universo base unificado."""
    if not all(p.exists() for p in [F_PSD_FIRMS, F_EMI_FIRMS, F_PSD_PERMS, F_EMI_PERMS]):
        missing = [p.name for p in [F_PSD_FIRMS, F_EMI_FIRMS, F_PSD_PERMS, F_EMI_PERMS] if not p.exists()]
        raise FileNotFoundError(f"Faltan archivos en {RAW_DIR}: {missing}")

    log.info("Leyendo CSVs FCA...")
    psd_firms = _read_fca_csv(F_PSD_FIRMS)
    emi_firms = _read_fca_csv(F_EMI_FIRMS)
    psd_perms = _read_fca_csv(F_PSD_PERMS)
    emi_perms = _read_fca_csv(F_EMI_PERMS)

    log.info(f"  PSD firms: {len(psd_firms)} | EMI firms: {len(emi_firms)}")
    log.info(f"  PSD perms: {len(psd_perms)} | EMI perms: {len(emi_perms)}")

    # --- Normalizar firms PSD ---
    psd_firms = psd_firms.rename(columns={
        "FRN": "frn",
        "Firm": "firm_name",
        "PSD Firm Status": "license_type_raw",
        "PSD Status Effective Date": "status_effective_date",
        "Sub Status": "sub_status",
    })
    psd_firms["regime"] = "PSD"

    # --- Normalizar firms EMI ---
    emi_firms = emi_firms.rename(columns={
        "FRN": "frn",
        "Firm": "firm_name",
        "Emoney Register Status": "license_type_raw",
        "Emoney Status Effective Date": "status_effective_date",
    })
    emi_firms["regime"] = "EMD"
    emi_firms["sub_status"] = ""

    # --- Concatenar ---
    cols = ["frn", "firm_name", "license_type_raw", "status_effective_date",
            "sub_status", "regime"]
    universe = pd.concat([psd_firms[cols], emi_firms[cols]], ignore_index=True)
    universe["frn"] = universe["frn"].astype(str).str.strip()
    universe["firm_name"] = universe["firm_name"].astype(str).str.strip()

    # --- Derivar status group y license_type limpio ---
    def _derive_status(s: str) -> str:
        s = str(s).lower()
        # Orden importa: revoked y cancelled tienen prioridad sobre cualquier otra señal
        if "revoked" in s:
            return "revoked"
        if "cancelled" in s or "no longer" in s:
            return "cancelled"
        # Activo: authorised, registered, o "Small *" (que no son ni cancelled ni revoked)
        if "authorised" in s or "registered" in s or "small" in s:
            return "active"
        return "other"

    def _derive_license_type(s: str) -> str:
        """
        Extrae el tipo limpio (API/SPI/AEMI/SEMI) sin importar si el status
        está prefijado con 'Cancelled - ' o sufijado con 'Revoked'.
        """
        s = str(s).lower()
        # Primero busca patrones específicos de EMI/PI
        # SEMI (Small EMI)
        if ("small" in s and "electronic money" in s) or "small emi" in s or "small e-money" in s:
            return "SEMI"
        # SPI (Small PI)
        if ("small" in s and "payment institution" in s) or "small pi" in s:
            return "SPI"
        # AEMI (Authorised EMI)
        if "electronic money" in s or "emi" in s or "e-money" in s or "emoney" in s:
            return "AEMI"
        # API (Authorised PI)
        if "payment institution" in s or " pi" in s or s.endswith("pi"):
            return "API"
        # Fallbacks por régimen general (cuando el status no especifica tipo)
        if "psd" in s:
            return "API"
        if "emd" in s:
            return "AEMI"
        return "OTHER"

    universe["status_group"] = universe["license_type_raw"].apply(_derive_status)
    universe["license_type"] = universe["license_type_raw"].apply(_derive_license_type)

    # --- Permissions: contar y listar por FRN ---
    psd_perms = psd_perms.rename(columns={
        "FRN": "frn", "Permission": "permission",
        "Active": "active", "Category": "category",
    })
    emi_perms = emi_perms.rename(columns={
        "FRN": "frn", "Permission": "permission",
        "Active": "active", "Category": "category",
    })
    all_perms = pd.concat([psd_perms, emi_perms], ignore_index=True)
    all_perms["frn"] = all_perms["frn"].astype(str).str.strip()
    all_perms["active_bool"] = all_perms["active"].astype(str).str.lower() == "true"

    # Filtramos permisos activos para el conteo principal
    active_perms = all_perms[all_perms["active_bool"]]
    perm_counts = active_perms.groupby("frn").agg(
        permissions_count=("permission", "nunique"),
        permissions_list=("permission", lambda x: " | ".join(sorted(set(x)))),
    ).reset_index()
    # Total histórico (incluyendo expirados)
    total_perms = all_perms.groupby("frn").agg(
        permissions_total_historic=("permission", "nunique"),
    ).reset_index()

    universe = universe.merge(perm_counts, on="frn", how="left")
    universe = universe.merge(total_perms, on="frn", how="left")
    universe["permissions_count"] = universe["permissions_count"].fillna(0).astype(int)
    universe["permissions_total_historic"] = universe["permissions_total_historic"].fillna(0).astype(int)
    universe["permissions_list"] = universe["permissions_list"].fillna("")

    # Eliminar duplicados de FRN si los hubiera (mantener primera ocurrencia)
    before = len(universe)
    universe = universe.drop_duplicates(subset="frn", keep="first")
    after = len(universe)
    if before != after:
        log.warning(f"Eliminados {before - after} duplicados de FRN")

    universe.to_csv(FCA_UNIVERSE, index=False)
    log.info(f"Universo FCA: {len(universe)} firmas → {FCA_UNIVERSE}")

    # Resumen por status_group y license_type
    log.info("\nDistribución por license_type × status_group:")
    log.info("\n" + pd.crosstab(universe["license_type"], universe["status_group"]).to_string())

    return universe


# ==============================================================================
# FASE 2: ENRIQUECIMIENTO FCA (postcode + trading + previous names)
# ==============================================================================

def enrich_fca(universe: pd.DataFrame) -> pd.DataFrame:
    """Para cada FRN, consulta /Names y /Address de FCA. Cachea."""
    fca = FCAClient()

    enriched_rows = []
    for _, row in tqdm(universe.iterrows(), total=len(universe),
                       desc="Enriquecimiento FCA"):
        frn = row["frn"]
        names_data = fca.names(frn)
        addr_data = fca.address(frn)

        # Extraer trading + previous names
        trading = []
        previous = []
        for item in (names_data.get("Data") or []):
            cur = item.get("Current Names", []) or []
            prev = item.get("Previous Names", []) or []
            for n in cur:
                nm = n.get("Name", "").strip()
                eff = n.get("Effective Date", "")
                if nm and nm.lower() != row["firm_name"].lower():
                    trading.append(nm)
            for n in prev:
                nm = n.get("Name", "").strip()
                if nm:
                    previous.append(nm)

        # Extraer postcode (primera dirección no vacía)
        postcode = ""
        for item in (addr_data.get("Data") or []):
            pc = item.get("Postcode", "") or item.get("Post Code", "")
            if pc and str(pc).strip():
                postcode = str(pc).strip()
                break

        enriched_rows.append({
            "frn": frn,
            "trading_names": " | ".join(sorted(set(trading))),
            "previous_names": " | ".join(sorted(set(previous))),
            "postcode": postcode,
        })

    enriched = pd.DataFrame(enriched_rows)
    universe_enriched = universe.merge(enriched, on="frn", how="left")
    universe_enriched.to_csv(FCA_ENRICHED, index=False)
    log.info(f"FCA enriquecido: {FCA_ENRICHED}")
    return universe_enriched


# ==============================================================================
# FASE 3: MATCHING CASCADA FCA → CH
# ==============================================================================

@dataclass
class MatchResult:
    frn: str
    fca_name: str
    matched: bool = False
    match_tier: str = "none"  # tier1_exact / tier2_postcode / tier3_fuzzy / borderline / none
    match_score: float = 0.0
    match_via_name: str = ""  # legal / trading / previous
    needs_review: bool = False
    ch_company_number: str = ""
    ch_name: str = ""
    ch_postcode: str = ""
    ch_status: str = ""
    n_candidates: int = 0
    failure_reason: str = ""


def _candidate_postcode(cand: dict) -> str:
    addr = cand.get("address", {}) or {}
    return normalize_postcode(addr.get("postal_code", ""))


def match_one(
    frn: str,
    legal_name: str,
    trading_names: list[str],
    previous_names: list[str],
    fca_postcode: str,
    ch: CHClient,
    log_writer,
) -> MatchResult:
    result = MatchResult(frn=str(frn), fca_name=legal_name)
    fca_pc = normalize_postcode(fca_postcode)
    norm_legal = normalize_name(legal_name)

    # Construir lista de búsquedas (legal + trading + previous), sin duplicar normalizados
    search_names: list[tuple[str, str]] = [(legal_name, "legal")]
    seen_norms = {norm_legal}
    for nm in trading_names:
        n = normalize_name(nm)
        if n and n not in seen_norms:
            search_names.append((nm, "trading"))
            seen_norms.add(n)
    for nm in previous_names:
        n = normalize_name(nm)
        if n and n not in seen_norms:
            search_names.append((nm, "previous"))
            seen_norms.add(n)

    all_candidates = []
    best_global_score = 0.0
    best_global_cand = None
    best_global_via = ""

    log_decisions: list[dict] = []

    for query_name, source_type in search_names:
        candidates = ch.search(query_name)
        all_candidates.extend(candidates)

        for cand in candidates:
            cand_name = cand.get("title", "")
            cand_norm = normalize_name(cand_name)
            cand_pc = _candidate_postcode(cand)

            # TIER 1: exacto normalizado vs nombre LEGAL FCA
            if cand_norm and cand_norm == norm_legal:
                log_decisions.append({
                    "tier": "tier1_exact", "via": source_type,
                    "candidate": cand_name, "score": 100, "accepted": True,
                })
                result.matched = True
                result.match_tier = "tier1_exact"
                result.match_score = 100.0
                result.match_via_name = source_type
                result.ch_company_number = cand.get("company_number", "")
                result.ch_name = cand_name
                result.ch_postcode = cand_pc
                result.ch_status = cand.get("company_status", "")
                result.n_candidates = len(all_candidates)
                log_writer({"frn": frn, "decisions": log_decisions, "outcome": "matched_tier1"})
                return result

            # Tracker global del mejor fuzzy
            score = fuzz.ratio(cand_norm, norm_legal)
            if score > best_global_score:
                best_global_score = score
                best_global_cand = cand
                best_global_via = source_type

    result.n_candidates = len(all_candidates)

    if not best_global_cand:
        result.failure_reason = "no_candidates_found"
        log_writer({"frn": frn, "decisions": [], "outcome": "no_candidates"})
        return result

    cand_pc = _candidate_postcode(best_global_cand)
    pc_match = bool(fca_pc and cand_pc and fca_pc == cand_pc)

    # TIER 2: fuzzy >= 95 + postcode coincide
    if best_global_score >= FUZZY_TIER2 and pc_match:
        result.matched = True
        result.match_tier = "tier2_postcode"
    # TIER 3: fuzzy >= 95 sin postcode → match con flag de revisión
    elif best_global_score >= FUZZY_TIER2:
        result.matched = True
        result.match_tier = "tier3_fuzzy"
        result.needs_review = True
    # BORDERLINE: 85-94 → no match automático, pero queda registrado
    elif best_global_score >= FUZZY_REVIEW:
        result.matched = False
        result.needs_review = True
        result.failure_reason = f"borderline_fuzzy_{best_global_score:.0f}"
    else:
        result.failure_reason = f"fuzzy_too_low_{best_global_score:.0f}"

    result.match_score = best_global_score
    result.match_via_name = best_global_via
    result.ch_company_number = best_global_cand.get("company_number", "")
    result.ch_name = best_global_cand.get("title", "")
    result.ch_postcode = cand_pc
    result.ch_status = best_global_cand.get("company_status", "")

    log_writer({
        "frn": frn,
        "best_score": best_global_score,
        "best_candidate": result.ch_name,
        "postcode_match": pc_match,
        "outcome": result.match_tier if result.matched else f"unmatched:{result.failure_reason}",
    })
    return result


def run_matching(enriched: pd.DataFrame) -> pd.DataFrame:
    ch = CHClient()
    results = []

    # Abrir log estructurado en modo append-line (jsonl)
    log_file = open(LOG_OUT, "w", encoding="utf-8")

    def log_writer(d: dict):
        log_file.write(json.dumps(d, ensure_ascii=False) + "\n")

    try:
        for _, row in tqdm(enriched.iterrows(), total=len(enriched),
                           desc="Matching FCA→CH"):
            trading = [n for n in str(row.get("trading_names", "")).split(" | ") if n]
            previous = [n for n in str(row.get("previous_names", "")).split(" | ") if n]
            r = match_one(
                frn=row["frn"],
                legal_name=row["firm_name"],
                trading_names=trading,
                previous_names=previous,
                fca_postcode=row.get("postcode", ""),
                ch=ch,
                log_writer=log_writer,
            )
            results.append(asdict(r))
    finally:
        log_file.close()

    matches_df = pd.DataFrame(results)
    matches_df.to_csv(MATCHES, index=False)

    # Stats
    total = len(matches_df)
    n_matched = matches_df["matched"].sum()
    log.info(f"\n=== RESULTADOS DE MATCHING ===")
    log.info(f"Total       : {total}")
    log.info(f"Matched     : {n_matched} ({n_matched/total:.1%})")
    log.info(f"Por tier:\n{matches_df[matches_df['matched']]['match_tier'].value_counts().to_string()}")
    log.info(f"Necesita review: {matches_df['needs_review'].sum()}")

    return matches_df


# ==============================================================================
# FASE 4: ENRIQUECER MATCHES CON DETALLES CH
# ==============================================================================

def enrich_ch(matches: pd.DataFrame) -> pd.DataFrame:
    ch = CHClient()
    matched = matches[matches["matched"]].copy()
    log.info(f"Enriqueciendo {len(matched)} matches con datos CH completos...")

    rows = []
    for _, row in tqdm(matched.iterrows(), total=len(matched), desc="CH details"):
        cn = row["ch_company_number"]
        if not cn:
            continue
        company = ch.company(cn)
        rows.append({
            "frn": row["frn"],
            "ch_company_status": company.get("company_status", ""),
            "ch_company_status_detail": company.get("company_status_detail", ""),
            "ch_incorporation_date": company.get("date_of_creation", ""),
            "ch_dissolution_date": company.get("date_of_cessation", ""),
            "ch_company_type": company.get("type", ""),
            "ch_jurisdiction": company.get("jurisdiction", ""),
            "ch_sic_codes": ",".join(company.get("sic_codes", []) or []),
        })

    enriched_ch = pd.DataFrame(rows)
    return matches.merge(enriched_ch, on="frn", how="left")


# ==============================================================================
# FASE 5: CONSTRUIR DATASET FINAL CON Y_EVENT HÍBRIDO
# ==============================================================================

def build_final_dataset(enriched_fca: pd.DataFrame, matches_with_ch: pd.DataFrame) -> pd.DataFrame:
    """Junta universo FCA + matches CH y construye Y_event."""
    df = enriched_fca.merge(
        matches_with_ch[[
            "frn", "matched", "match_tier", "match_score", "match_via_name",
            "needs_review", "ch_company_number", "ch_name", "ch_postcode",
            "ch_company_status", "ch_company_status_detail",
            "ch_incorporation_date", "ch_dissolution_date",
            "ch_company_type", "ch_jurisdiction", "ch_sic_codes",
            "n_candidates", "failure_reason",
        ]],
        on="frn", how="left",
    )
    df["matched"] = df["matched"].fillna(False)
    df["needs_review"] = df["needs_review"].fillna(False)

    # --- Y_event HÍBRIDO ---
    # y_revoked: solo revocaciones explícitas
    df["y_revoked"] = (df["status_group"] == "revoked").astype(int)

    # y_exit_broad: cualquier salida del registro
    df["y_exit_broad"] = df["status_group"].isin(["revoked", "cancelled"]).astype(int)

    # y_event: revoked OR (cancelled AND CH en distress)
    ch_status_lower = df["ch_company_status"].astype(str).str.lower().str.strip()
    df["ch_in_distress"] = ch_status_lower.isin(CH_DISTRESS_STATUSES).astype(int)
    df["y_event"] = (
        (df["status_group"] == "revoked")
        | ((df["status_group"] == "cancelled") & (df["ch_in_distress"] == 1))
    ).astype(int)

    # Variable diagnóstica: cancellation con CH activa (probable salida voluntaria sin distress)
    df["cancellation_with_active_ch"] = (
        (df["status_group"] == "cancelled") & (ch_status_lower == "active")
    ).astype(int)

    df.to_csv(DATASET_OUT, index=False)
    log.info(f"\n=== dataset_step1.csv listo: {DATASET_OUT} ===")
    log.info(f"Total firmas       : {len(df)}")
    log.info(f"Matched con CH     : {df['matched'].sum()} ({df['matched'].mean():.1%})")
    log.info(f"y_revoked = 1      : {df['y_revoked'].sum()}")
    log.info(f"y_event = 1        : {df['y_event'].sum()}")
    log.info(f"y_exit_broad = 1   : {df['y_exit_broad'].sum()}")
    log.info(f"Cancelaciones con CH activa (no distress): {df['cancellation_with_active_ch'].sum()}")

    # --- Audit trail ---
    audit_cols = [
        "frn", "firm_name", "license_type", "status_group", "regime",
        "matched", "match_tier", "match_score", "match_via_name",
        "needs_review", "n_candidates", "failure_reason",
        "ch_company_number", "ch_name", "ch_company_status",
    ]
    df[audit_cols].to_csv(AUDIT_OUT, index=False)
    log.info(f"Audit trail: {AUDIT_OUT}")

    return df


# ==============================================================================
# CLI
# ==============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["extract-fca", "match", "enrich-ch", "build", "all"])
    args = p.parse_args()

    if args.command in ("extract-fca", "all"):
        if FCA_UNIVERSE.exists() and args.command != "all":
            log.info(f"{FCA_UNIVERSE} ya existe. Continuando con enriquecimiento.")
            universe = pd.read_csv(FCA_UNIVERSE)
        else:
            universe = build_fca_universe()
        if not FCA_ENRICHED.exists() or args.command == "all":
            enrich_fca(universe)

    if args.command in ("match", "all"):
        if not FCA_ENRICHED.exists():
            raise FileNotFoundError(f"Falta {FCA_ENRICHED}. Corre 'extract-fca' primero.")
        enriched = pd.read_csv(FCA_ENRICHED)
        run_matching(enriched)

    if args.command in ("enrich-ch", "all"):
        if not MATCHES.exists():
            raise FileNotFoundError(f"Falta {MATCHES}. Corre 'match' primero.")
        matches = pd.read_csv(MATCHES)
        matches_with_ch = enrich_ch(matches)
        matches_with_ch.to_csv(MATCHES, index=False)  # sobrescribe con columnas extra

    if args.command in ("build", "all"):
        if not FCA_ENRICHED.exists() or not MATCHES.exists():
            raise FileNotFoundError("Faltan inputs intermedios. Corre 'all' o las fases en orden.")
        enriched_fca = pd.read_csv(FCA_ENRICHED)
        matches = pd.read_csv(MATCHES)
        build_final_dataset(enriched_fca, matches)


if __name__ == "__main__":
    main()
