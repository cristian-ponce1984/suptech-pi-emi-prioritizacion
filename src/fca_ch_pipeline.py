"""
fca_ch_pipeline.py
===================

Pipeline para construir el dataset_step1 del TFM:
1) Extracción de Payment Institutions + EMIs desde la FCA Financial Services Register
2) Extracción de datos corporativos desde Companies House
3) Matching en cascada (exacto normalizado -> normalizado+postcode -> fuzzy)
4) Diagnóstico del match rate con explicación por caso

Autor: Cristián Ponce González — MUFIB 2025-26
Tutora: Luz Mary Pinzón

USO BÁSICO
----------
    # Instalar dependencias
    pip install requests pandas rapidfuzz tqdm python-dotenv

    # Configurar API keys en .env (ver .env.example)
    cp .env.example .env
    # editar .env con tus credenciales

    # Ejecutar pipeline completo
    python fca_ch_pipeline.py all

    # O por fases:
    python fca_ch_pipeline.py extract-fca
    python fca_ch_pipeline.py extract-ch
    python fca_ch_pipeline.py match
    python fca_ch_pipeline.py diagnose

    # Diagnosticar tu dataset actual (match rate 49.6%):
    python fca_ch_pipeline.py diagnose-existing --dataset tu_dataset.csv

OBTENCIÓN DE API KEYS
---------------------
FCA: https://register.fca.org.uk/Developer/s/
    Registrarse -> generar API key -> guardar email + key
    Gratuito, sin SLA, sin rate limit oficial (pero sé educado: <5 req/s)

Companies House: https://developer.company-information.service.gov.uk/
    Crear cuenta -> "Your applications" -> "Create an application" -> Live
    -> "Create a new key" -> REST API -> copiar API key
    Rate limit: 600 requests / 5 minutos por IP
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from rapidfuzz import fuzz, process
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # opcional

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

# API keys (leídas desde .env o variables de entorno)
FCA_EMAIL = os.getenv("FCA_EMAIL", "")
FCA_API_KEY = os.getenv("FCA_API_KEY", "")
CH_API_KEY = os.getenv("CH_API_KEY", "")

# Endpoints
FCA_BASE = "https://register.fca.org.uk/services/V0.1"
CH_BASE = "https://api.company-information.service.gov.uk"

# Paths
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

FCA_RAW = DATA_DIR / "fca_firms_raw.json"
FCA_CSV = DATA_DIR / "fca_firms.csv"
CH_RAW = DATA_DIR / "ch_candidates_raw.json"
MATCHES_CSV = DATA_DIR / "matches.csv"
DATASET_STEP1 = DATA_DIR / "dataset_step1.csv"
DIAGNOSTIC_CSV = DATA_DIR / "match_diagnostic.csv"

# Tipos de firma que nos interesan (claves del FCA)
# Nota: los valores exactos dependen del endpoint; los filtramos por
# PSD/EMD permissions más abajo
PSD_EMD_TYPES = {
    "Authorised Payment Institution",
    "Small Payment Institution",
    "Authorised Electronic Money Institution",
    "Small Electronic Money Institution",
}

# Fuzzy matching threshold (0-100)
FUZZY_THRESHOLD_STRICT = 95  # match directo
FUZZY_THRESHOLD_REVIEW = 85  # match con revisión manual

# Rate limiting
CH_REQUESTS_PER_5MIN = 550  # margen sobre 600
FCA_REQUEST_DELAY = 0.25    # 4 req/s

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("pipeline")


# ==============================================================================
# NORMALIZACIÓN DE NOMBRES (la pieza clave del matching)
# ==============================================================================

# Sufijos legales UK a eliminar. Orden importa: más largos primero.
LEGAL_SUFFIXES = [
    "public limited company",
    "limited liability partnership",
    "private unlimited company",
    "limited",
    "ltd",
    "plc",
    "llp",
    "lp",
    "llc",
    "inc",
    "incorporated",
    "corporation",
    "corp",
    "group",
    "holdings",
    "holding",
    "uk",
    "(uk)",
    "europe",
    "(europe)",
]

# Palabras genéricas que conviene ignorar al comparar nombres
STOPWORDS = {"the", "and", "&", "of", "for", ""}

def normalize_name(name: str) -> str:
    """
    Normalización agresiva pero reversible para matching:
    - minúsculas
    - elimina puntuación (incluyendo puntos en 'Ltd.')
    - elimina sufijos legales
    - elimina artículos y conectores
    - colapsa espacios múltiples
    """
    if not name or not isinstance(name, str):
        return ""

    s = name.lower().strip()

    # Reemplazar & por 'and' antes de eliminar puntuación
    s = s.replace("&", " and ")

    # Eliminar puntuación (mantener espacios y alfanumérico)
    s = re.sub(r"[^a-z0-9\s]", " ", s)

    # Colapsar espacios
    s = re.sub(r"\s+", " ", s).strip()

    # Eliminar sufijos legales (pueden aparecer varias veces: "X Ltd UK")
    changed = True
    while changed:
        changed = False
        for suffix in LEGAL_SUFFIXES:
            pattern = rf"(^|\s){re.escape(suffix)}(\s|$)"
            new_s = re.sub(pattern, " ", s).strip()
            if new_s != s:
                s = re.sub(r"\s+", " ", new_s).strip()
                changed = True

    # Eliminar stopwords
    tokens = [t for t in s.split() if t not in STOPWORDS]
    return " ".join(tokens)


def normalize_postcode(postcode: str) -> str:
    """Normaliza postcode UK: mayúsculas, sin espacios."""
    if not postcode or not isinstance(postcode, str):
        return ""
    return re.sub(r"\s+", "", postcode.upper())


# ==============================================================================
# CLIENTE FCA
# ==============================================================================

class FCAClient:
    """Cliente minimalista para FCA FS Register API."""

    def __init__(self, email: str, api_key: str):
        if not email or not api_key:
            raise ValueError(
                "FCA_EMAIL y FCA_API_KEY deben estar configurados en .env"
            )
        self.headers = {
            "Accept": "application/json",
            "X-Auth-Email": email,
            "X-Auth-Key": api_key,
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        url = f"{FCA_BASE}{path}"
        for attempt in range(3):
            try:
                r = self.session.get(url, params=params, timeout=30)
                r.raise_for_status()
                time.sleep(FCA_REQUEST_DELAY)
                return r.json()
            except requests.exceptions.RequestException as e:
                log.warning(f"FCA error ({attempt+1}/3) en {path}: {e}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"FCA: fallo tras 3 intentos en {path}")

    def search_psd_emd_firms(self) -> list[dict]:
        """
        Obtiene todas las firmas PSD/EMD. La API no permite filtrar
        directamente por tipo, así que usamos búsquedas por término y
        luego filtramos por permissions.

        Estrategia alternativa si la API oficial no devuelve lista completa:
        descargar el PSD/EMD Firms file desde el portal del FCA.
        """
        log.info("Buscando firmas PSD/EMD en FCA Register...")

        # Buscar por términos amplios y deduplicar por FRN.
        # NOTA: la FCA API no expone un endpoint 'listar todas las PI/EMI'
        # directamente; la aproximación práctica es:
        #   (a) descargar el CSV del FS Register filtrado manualmente, o
        #   (b) usar /Search con queries amplias y filtrar por permissions.
        # Aquí implementamos (b) pero recomendamos (a) para completitud.

        queries = [
            "payment",
            "e-money",
            "electronic money",
            "emi",
            "payment institution",
        ]
        seen_frns = set()
        firms = []

        for q in queries:
            try:
                data = self._get("/Search", params={"q": q, "type": "firm"})
                for item in data.get("Data", []):
                    frn = str(item.get("Reference Number", ""))
                    if frn and frn not in seen_frns:
                        seen_frns.add(frn)
                        firms.append(item)
            except Exception as e:
                log.error(f"Error buscando '{q}': {e}")

        log.info(f"Firmas candidatas (sin filtrar por permissions): {len(firms)}")
        return firms

    def get_firm_details(self, frn: str) -> dict:
        """Trae detalles completos de una firma por FRN."""
        details = {"FRN": frn}
        try:
            details["core"] = self._get(f"/Firm/{frn}")
            details["names"] = self._get(f"/Firm/{frn}/Names")
            details["address"] = self._get(f"/Firm/{frn}/Address")
            details["permissions"] = self._get(f"/Firm/{frn}/Permissions")
            details["requirements"] = self._get(f"/Firm/{frn}/Requirements")
        except Exception as e:
            log.warning(f"Error obteniendo detalles de FRN {frn}: {e}")
        return details


def load_from_fca_csv_extract(csv_path: Path) -> pd.DataFrame:
    """
    Ruta alternativa RECOMENDADA: carga el CSV descargado manualmente
    desde el FS Register web.

    Paso a paso:
    1) Ir a https://register.fca.org.uk/s/
    2) Buscar: "Authorised Payment Institution" -> filtrar por Status
    3) Exportar resultados (hay botón "Export to CSV")
    4) Repetir para los 4 tipos (API, SPI, AEMI, SEMI)
    5) Concatenar los 4 CSVs y pasarlos a este script
    """
    log.info(f"Cargando extract manual del FCA desde {csv_path}")
    df = pd.read_csv(csv_path)
    log.info(f"Cargadas {len(df)} filas del CSV FCA")
    return df


# ==============================================================================
# CLIENTE COMPANIES HOUSE
# ==============================================================================

class CHClient:
    """Cliente para Companies House Public Data API."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("CH_API_KEY debe estar configurada en .env")
        self.session = requests.Session()
        self.session.auth = (api_key, "")  # HTTP Basic: key como username
        self._request_times: list[float] = []

    def _throttle(self):
        """Rate limit: 600 req / 5min por IP. Usamos 550 con margen."""
        now = time.time()
        cutoff = now - 300  # 5 min
        self._request_times = [t for t in self._request_times if t > cutoff]
        if len(self._request_times) >= CH_REQUESTS_PER_5MIN:
            wait = 300 - (now - self._request_times[0]) + 1
            log.info(f"CH rate limit: esperando {wait:.0f}s")
            time.sleep(max(wait, 1))
        self._request_times.append(time.time())

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        self._throttle()
        url = f"{CH_BASE}{path}"
        for attempt in range(3):
            try:
                r = self.session.get(url, params=params, timeout=30)
                if r.status_code == 404:
                    return {}
                if r.status_code == 429:
                    log.warning("CH 429 Too Many Requests — esperando 60s")
                    time.sleep(60)
                    continue
                r.raise_for_status()
                return r.json()
            except requests.exceptions.RequestException as e:
                log.warning(f"CH error ({attempt+1}/3) en {path}: {e}")
                time.sleep(2 ** attempt)
        return {}

    def search_company(self, name: str, items_per_page: int = 20) -> list[dict]:
        """Busca empresa por nombre. Devuelve top-K candidatos."""
        if not name:
            return []
        data = self._get(
            "/search/companies",
            params={"q": name, "items_per_page": items_per_page},
        )
        return data.get("items", [])

    def get_company(self, company_number: str) -> dict:
        return self._get(f"/company/{company_number}")

    def get_officers(self, company_number: str) -> dict:
        return self._get(
            f"/company/{company_number}/officers",
            params={"items_per_page": 100},
        )

    def get_pscs(self, company_number: str) -> dict:
        return self._get(
            f"/company/{company_number}/persons-with-significant-control",
            params={"items_per_page": 100},
        )

    def get_filing_history(self, company_number: str) -> dict:
        return self._get(
            f"/company/{company_number}/filing-history",
            params={"items_per_page": 100},
        )


# ==============================================================================
# MATCHER CON ESTRATEGIA EN CASCADA
# ==============================================================================

@dataclass
class MatchResult:
    frn: str
    fca_name: str
    fca_name_normalized: str
    fca_postcode: str
    matched: bool = False
    match_tier: str = "none"  # 'tier1_exact', 'tier2_postcode', 'tier3_fuzzy', 'none'
    match_score: float = 0.0
    ch_company_number: str = ""
    ch_name: str = ""
    ch_postcode: str = ""
    ch_status: str = ""
    failure_reason: str = ""
    candidates_seen: int = 0
    needs_review: bool = False


class CascadeMatcher:
    """
    Matching en 3 niveles:
      Tier 1: nombre normalizado == nombre normalizado  (más estricto)
      Tier 2: fuzzy >= 95 Y postcode coincide          (alta confianza)
      Tier 3: fuzzy >= 95 sin postcode                  (revisar)
              fuzzy 85-94                               (revisión manual)
    """

    def __init__(self, ch_client: CHClient):
        self.ch = ch_client

    def match_firm(
        self,
        frn: str,
        fca_name: str,
        fca_postcode: str = "",
        alternative_names: Optional[list[str]] = None,
    ) -> MatchResult:
        alt = alternative_names or []
        search_names = [fca_name] + alt
        result = MatchResult(
            frn=str(frn),
            fca_name=fca_name,
            fca_name_normalized=normalize_name(fca_name),
            fca_postcode=normalize_postcode(fca_postcode),
        )

        best_candidate = None
        best_score = 0.0
        all_candidates = []

        for name in search_names:
            if not name:
                continue
            candidates = self.ch.search_company(name, items_per_page=20)
            all_candidates.extend(candidates)
            for cand in candidates:
                cand_name = cand.get("title", "")
                cand_norm = normalize_name(cand_name)

                # Tier 1: exacto normalizado
                if cand_norm and cand_norm == result.fca_name_normalized:
                    result.matched = True
                    result.match_tier = "tier1_exact"
                    result.match_score = 100.0
                    result.ch_company_number = cand.get("company_number", "")
                    result.ch_name = cand_name
                    result.ch_postcode = normalize_postcode(
                        cand.get("address", {}).get("postal_code", "")
                    )
                    result.ch_status = cand.get("company_status", "")
                    result.candidates_seen = len(all_candidates)
                    return result

                # Trackear mejor fuzzy
                score = fuzz.ratio(cand_norm, result.fca_name_normalized)
                if score > best_score:
                    best_score = score
                    best_candidate = cand

        result.candidates_seen = len(all_candidates)

        if not best_candidate:
            result.failure_reason = "no_candidates_found"
            return result

        cand_postcode = normalize_postcode(
            best_candidate.get("address", {}).get("postal_code", "")
        )
        postcode_match = (
            result.fca_postcode
            and cand_postcode
            and result.fca_postcode == cand_postcode
        )

        # Tier 2: fuzzy alto + postcode
        if best_score >= FUZZY_THRESHOLD_STRICT and postcode_match:
            result.matched = True
            result.match_tier = "tier2_postcode"
        # Tier 3a: fuzzy muy alto sin postcode → match con flag
        elif best_score >= FUZZY_THRESHOLD_STRICT:
            result.matched = True
            result.match_tier = "tier3_fuzzy"
            result.needs_review = not postcode_match  # revisar si sin postcode
        # Tier 3b: fuzzy medio → revisión manual
        elif best_score >= FUZZY_THRESHOLD_REVIEW:
            result.matched = False
            result.needs_review = True
            result.failure_reason = f"fuzzy_borderline_{best_score:.0f}"
        else:
            result.failure_reason = f"fuzzy_low_{best_score:.0f}"

        result.match_score = best_score
        result.ch_company_number = best_candidate.get("company_number", "")
        result.ch_name = best_candidate.get("title", "")
        result.ch_postcode = cand_postcode
        result.ch_status = best_candidate.get("company_status", "")
        return result


# ==============================================================================
# DIAGNÓSTICO
# ==============================================================================

def classify_failure(row: pd.Series) -> str:
    """
    Clasifica fallos de match en categorías accionables.
    Úsalo tanto con el output del pipeline como con un dataset externo.
    """
    name = str(row.get("fca_name", "")).lower()
    reason = str(row.get("failure_reason", ""))

    # Señales de entidad potencialmente no-UK o branch
    foreign_markers = [
        " sa", " sas", " gmbh", " ag", " bv", " nv", " spa", " srl",
        " oy", " ab", " ou", " uab", " as", " ehf", " sàrl",
    ]
    if any(m in f" {name} " for m in foreign_markers):
        return "probable_foreign_entity"

    if "branch" in name or "ireland" in name or "netherlands" in name:
        return "probable_branch_or_foreign"

    if reason == "no_candidates_found":
        return "not_in_ch_index"

    if reason.startswith("fuzzy_borderline"):
        return "needs_manual_review"

    if reason.startswith("fuzzy_low"):
        return "likely_different_legal_entity"

    return "uncategorized"


def diagnose_existing_dataset(dataset_path: Path) -> pd.DataFrame:
    """
    Diagnostica un dataset FCA+CH existente: identifica POR QUÉ los
    no-matched no hicieron match. Funciona incluso si el dataset original
    no tiene toda la info — hace su mejor esfuerzo.

    Se espera que el CSV tenga al menos: fca_name, matched (o ch_company_number)
    Opcional: fca_postcode, ch_name, failure_reason
    """
    log.info(f"Diagnosticando dataset en {dataset_path}")
    df = pd.read_csv(dataset_path)

    # Inferir campo 'matched' si no existe
    if "matched" not in df.columns:
        if "ch_company_number" in df.columns:
            df["matched"] = df["ch_company_number"].notna() & (
                df["ch_company_number"].astype(str).str.strip() != ""
            )
        else:
            log.error("No puedo inferir si hubo match. Necesito 'matched' o 'ch_company_number'")
            return df

    total = len(df)
    matched = df["matched"].sum()
    log.info(f"Total: {total} | Matched: {matched} ({matched/total:.1%})")

    unmatched = df[~df["matched"]].copy()
    if "failure_reason" not in unmatched.columns:
        unmatched["failure_reason"] = "unknown"

    unmatched["failure_category"] = unmatched.apply(classify_failure, axis=1)

    print("\n=== BREAKDOWN DE NO-MATCHES ===")
    print(unmatched["failure_category"].value_counts().to_string())
    print()

    # Sample por categoría
    print("=== EJEMPLOS POR CATEGORÍA (5 por tipo) ===")
    for cat, group in unmatched.groupby("failure_category"):
        print(f"\n--- {cat} ({len(group)}) ---")
        cols = [c for c in ["fca_name", "fca_postcode", "ch_name"] if c in group.columns]
        print(group[cols].head(5).to_string(index=False))

    unmatched.to_csv(DIAGNOSTIC_CSV, index=False)
    log.info(f"Diagnóstico guardado en {DIAGNOSTIC_CSV}")
    return unmatched


# ==============================================================================
# PIPELINE PRINCIPAL
# ==============================================================================

def run_extract_fca(fca_csv_manual: Optional[Path] = None) -> pd.DataFrame:
    """Fase 1: extracción FCA."""
    if fca_csv_manual and fca_csv_manual.exists():
        df = load_from_fca_csv_extract(fca_csv_manual)
    else:
        log.warning(
            "No se proporcionó CSV manual. Usando API FCA (puede no traer "
            "el universo completo). Recomendado: descargar manualmente del "
            "FS Register web y pasar --fca-csv."
        )
        client = FCAClient(FCA_EMAIL, FCA_API_KEY)
        firms = client.search_psd_emd_firms()
        rows = []
        for firm in tqdm(firms, desc="Detallando firmas FCA"):
            frn = str(firm.get("Reference Number", ""))
            details = client.get_firm_details(frn)
            rows.append({
                "frn": frn,
                "fca_name": firm.get("Name", ""),
                "status": firm.get("Status", ""),
                "details": details,
            })
        df = pd.DataFrame(rows)

    # Normalizar columnas esperadas
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
    df.to_csv(FCA_CSV, index=False)
    log.info(f"FCA dataset guardado: {FCA_CSV} ({len(df)} filas)")
    return df


def run_match(fca_df: pd.DataFrame) -> pd.DataFrame:
    """Fase 2-3: extracción CH + matching en cascada."""
    ch_client = CHClient(CH_API_KEY)
    matcher = CascadeMatcher(ch_client)

    # Columnas esperadas en fca_df (ajustar según tu CSV del FCA)
    name_col = _find_col(fca_df, ["fca_name", "name", "firm_name", "trading_name"])
    frn_col = _find_col(fca_df, ["frn", "reference_number", "firm_reference"])
    postcode_col = _find_col(fca_df, ["postcode", "postal_code", "fca_postcode"])

    if not name_col or not frn_col:
        raise ValueError(
            f"No encuentro columna de nombre o FRN. Columnas disponibles: "
            f"{list(fca_df.columns)}"
        )

    results = []
    for _, row in tqdm(
        fca_df.iterrows(),
        total=len(fca_df),
        desc="Matching FCA -> CH",
    ):
        name = str(row[name_col]) if pd.notna(row[name_col]) else ""
        frn = str(row[frn_col]) if pd.notna(row[frn_col]) else ""
        postcode = str(row[postcode_col]) if postcode_col and pd.notna(row.get(postcode_col)) else ""

        # Alternative names si tu CSV los tiene en columna separada
        alt_names = []
        for alt_col in ["trading_name", "previous_name", "alternative_names"]:
            if alt_col in fca_df.columns and pd.notna(row.get(alt_col)):
                alt_names.append(str(row[alt_col]))

        try:
            r = matcher.match_firm(frn, name, postcode, alt_names)
            results.append(asdict(r))
        except Exception as e:
            log.error(f"Error matching FRN {frn}: {e}")
            results.append({
                "frn": frn, "fca_name": name, "matched": False,
                "failure_reason": f"exception: {e}",
            })

    matches_df = pd.DataFrame(results)
    matches_df.to_csv(MATCHES_CSV, index=False)

    # Stats
    total = len(matches_df)
    matched = matches_df["matched"].sum()
    by_tier = matches_df[matches_df["matched"]]["match_tier"].value_counts()
    log.info(f"\n=== MATCH RESULTS ===")
    log.info(f"Total: {total}")
    log.info(f"Matched: {matched} ({matched/total:.1%})")
    log.info(f"Por tier:\n{by_tier.to_string()}")
    log.info(f"Necesita revisión manual: {matches_df['needs_review'].sum()}")

    return matches_df


def run_enrich_ch(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Fase 4: enriquecer las firmas matcheadas con datos CH completos."""
    ch = CHClient(CH_API_KEY)
    matched = matches_df[matches_df["matched"]].copy()
    log.info(f"Enriqueciendo {len(matched)} matches con datos CH completos...")

    enriched = []
    for _, row in tqdm(matched.iterrows(), total=len(matched), desc="CH details"):
        cn = row["ch_company_number"]
        if not cn:
            continue
        company = ch.get_company(cn)
        officers = ch.get_officers(cn)
        pscs = ch.get_pscs(cn)

        enriched.append({
            "frn": row["frn"],
            "ch_company_number": cn,
            "ch_status": company.get("company_status", ""),
            "ch_incorporation_date": company.get("date_of_creation", ""),
            "ch_dissolution_date": company.get("date_of_cessation", ""),
            "ch_company_type": company.get("type", ""),
            "ch_sic_codes": ",".join(company.get("sic_codes", [])),
            "ch_officers_count": officers.get("total_results", 0),
            "ch_officers_active": sum(
                1 for o in officers.get("items", [])
                if not o.get("resigned_on")
            ),
            "ch_psc_count": pscs.get("total_results", 0),
            "match_tier": row["match_tier"],
            "match_score": row["match_score"],
        })

    enriched_df = pd.DataFrame(enriched)
    final = matches_df.merge(enriched_df, on="frn", how="left", suffixes=("", "_ch"))
    final.to_csv(DATASET_STEP1, index=False)
    log.info(f"dataset_step1 guardado: {DATASET_STEP1} ({len(final)} filas)")
    return final


def _find_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Pipeline FCA + Companies House para TFM MUFIB"
    )
    parser.add_argument(
        "command",
        choices=[
            "extract-fca", "match", "enrich", "diagnose",
            "diagnose-existing", "all",
        ],
        help="Fase del pipeline a ejecutar",
    )
    parser.add_argument(
        "--fca-csv",
        type=Path,
        default=None,
        help="CSV del FCA descargado manualmente (recomendado)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset existente para diagnosticar (comando diagnose-existing)",
    )
    args = parser.parse_args()

    if args.command == "extract-fca":
        run_extract_fca(args.fca_csv)

    elif args.command == "match":
        fca_df = pd.read_csv(FCA_CSV)
        run_match(fca_df)

    elif args.command == "enrich":
        matches_df = pd.read_csv(MATCHES_CSV)
        run_enrich_ch(matches_df)

    elif args.command == "diagnose":
        if not MATCHES_CSV.exists():
            log.error(f"No existe {MATCHES_CSV}. Ejecuta 'match' primero.")
            return
        diagnose_existing_dataset(MATCHES_CSV)

    elif args.command == "diagnose-existing":
        if not args.dataset:
            log.error("--dataset es obligatorio para diagnose-existing")
            return
        diagnose_existing_dataset(args.dataset)

    elif args.command == "all":
        fca_df = run_extract_fca(args.fca_csv)
        matches_df = run_match(fca_df)
        run_enrich_ch(matches_df)
        diagnose_existing_dataset(MATCHES_CSV)


if __name__ == "__main__":
    main()
