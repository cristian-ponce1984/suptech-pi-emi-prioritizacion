"""
download_ixbrl.py
==================
Descarga los documentos iXBRL listados en data/ixbrl_manifest.csv usando
la API de documentos de Companies House.

DISEÑO
------
- Endpoint: https://document-api.company-information.service.gov.uk/document/{id}/content
- Header  : Accept: application/xhtml+xml  (para iXBRL en lugar de PDF)
- Auth    : misma API key del API principal (CH_API_KEY en .env)
- Caché   : cache/ixbrl_docs/{document_id}.xhtml
- Rate limit: respeta el límite de 600 requests / 5 min (mismo que API principal)
- Reanudable: re-ejecutar saltea documentos ya cacheados

PASOS
-----
1) Test con 1 documento al inicio para validar autenticación y formato.
2) Itera sobre el manifest, descarga lo que falta.
3) Al final reporta cobertura: cuántos OK, cuántos fallidos, cuántos PDF (no iXBRL).

USO
---
    python download_ixbrl.py test            # solo prueba con 1 doc, sin descargar todo
    python download_ixbrl.py run             # descarga completa
    python download_ixbrl.py status          # ver cuántos archivos en caché actualmente

OUTPUTS
-------
cache/ixbrl_docs/{document_id}.xhtml    # documentos descargados
data/ixbrl_download_log.csv             # log de descargas (status por documento)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import logging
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
DOC_API_BASE = "https://document-api.company-information.service.gov.uk"

ROOT = Path(".")
DATA = ROOT / "data"
CACHE_DIR = ROOT / "cache" / "ixbrl_docs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

INPUT_MANIFEST = DATA / "ixbrl_manifest.csv"
OUT_LOG = DATA / "ixbrl_download_log.csv"

# Rate limiting (igual que API principal, conservador)
REQUESTS_PER_5MIN = 550
REQUEST_DELAY = 0.05   # pequeño espaciado entre requests

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline_ixbrl.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("download_ixbrl")


# ==============================================================================
# CLIENTE
# ==============================================================================

class DocAPIClient:
    """Cliente para Companies House Document API con rate limiting."""

    def __init__(self):
        if not CH_API_KEY:
            raise RuntimeError("Configura CH_API_KEY en .env")
        self.s = requests.Session()
        # Document API usa la misma auth (basic) que API principal
        self.s.auth = (CH_API_KEY, "")
        self._req_times: list[float] = []

    def _throttle(self):
        now = time.time()
        self._req_times = [t for t in self._req_times if t > now - 300]
        if len(self._req_times) >= REQUESTS_PER_5MIN:
            wait = 300 - (now - self._req_times[0]) + 1
            log.info(f"Rate limit: durmiendo {wait:.0f}s")
            time.sleep(max(wait, 1))
        self._req_times.append(time.time())

    def fetch_document(self, document_id: str) -> dict:
        """
        Devuelve dict con:
            - status: "ok" | "not_found" | "pdf_only" | "error"
            - content: bytes (si OK iXBRL) o None
            - content_type: header del response
            - http_status: código HTTP
            - message: si error
        """
        url = f"{DOC_API_BASE}/document/{document_id}/content"
        # Accept permisivo: priorizar xhtml/xml/html para iXBRL, fallback a PDF, fallback a cualquier cosa
        # Companies House devuelve el formato real disponible en Content-Type
        headers = {
            "Accept": "application/xhtml+xml,application/xml,text/html,application/pdf,*/*;q=0.5"
        }

        for attempt in range(3):
            self._throttle()
            try:
                r = self.s.get(url, headers=headers, timeout=60, allow_redirects=True)
                if r.status_code == 404:
                    return {"status": "not_found", "http_status": 404,
                            "content": None, "content_type": None, "message": "404"}
                if r.status_code == 429:
                    log.warning("HTTP 429: durmiendo 60s")
                    time.sleep(60)
                    continue
                if r.status_code == 406:
                    # Servidor no puede entregar ningún formato aceptable
                    return {"status": "not_acceptable", "http_status": 406,
                            "content": None, "content_type": None,
                            "message": "406 Not Acceptable - documento sin formato compatible"}
                if r.status_code >= 500:
                    log.warning(f"HTTP {r.status_code}, reintento {attempt+1}/3")
                    time.sleep(2 ** attempt)
                    continue
                r.raise_for_status()

                # Verificar content-type para decidir si es iXBRL o PDF
                ct = (r.headers.get("Content-Type") or "").lower()

                # PDF: no parseable como iXBRL pero lo guardamos (puede ser útil después)
                if "pdf" in ct and "xhtml" not in ct and "xml" not in ct:
                    return {"status": "pdf_only", "http_status": r.status_code,
                            "content": r.content, "content_type": ct,
                            "message": "Documento solo en PDF"}

                time.sleep(REQUEST_DELAY)
                return {"status": "ok", "http_status": r.status_code,
                        "content": r.content, "content_type": ct, "message": ""}

            except requests.RequestException as e:
                log.warning(f"Error reintento {attempt+1}/3 doc={document_id}: {e}")
                time.sleep(2 ** attempt)

        return {"status": "error", "http_status": 0,
                "content": None, "content_type": None,
                "message": "max_retries_exceeded"}


# ==============================================================================
# FUNCIONES PRINCIPALES
# ==============================================================================

def doc_cache_path(document_id: str) -> Path:
    return CACHE_DIR / f"{document_id}.xhtml"


def is_cached(document_id: str) -> bool:
    p = doc_cache_path(document_id)
    return p.exists() and p.stat().st_size > 0


def run_test():
    """Test con 1 documento aleatorio para validar autenticación y formato."""
    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(f"Falta {INPUT_MANIFEST}")

    manifest = pd.read_csv(INPUT_MANIFEST)
    # Filtrar solo los que tienen document_id
    manifest = manifest[manifest["has_document_link"] == 1].copy()
    if len(manifest) == 0:
        raise ValueError("No hay documentos con document_id en el manifest")

    # Tomar uno reciente (más probable que esté disponible)
    manifest["filing_date_parsed"] = pd.to_datetime(manifest["filing_date"], errors="coerce")
    test_row = manifest.sort_values("filing_date_parsed", ascending=False).iloc[0]
    doc_id = test_row["document_id"]

    print(f"\n=== TEST DE DESCARGA ===")
    print(f"Documento elegido: {doc_id}")
    print(f"FRN              : {test_row['frn']}")
    print(f"Fecha filing     : {test_row['filing_date']}")
    print(f"Descripción      : {test_row.get('description', 'n/a')}")
    print(f"\nIntentando descargar...")

    client = DocAPIClient()
    result = client.fetch_document(doc_id)

    print(f"\nStatus      : {result['status']}")
    print(f"HTTP        : {result['http_status']}")
    print(f"Content-Type: {result['content_type']}")
    if result['status'] == "ok":
        size_kb = len(result['content']) / 1024
        print(f"Tamaño      : {size_kb:.1f} KB")
        # Guardar el test al caché
        path = doc_cache_path(doc_id)
        path.write_bytes(result['content'])
        print(f"\n✓ Guardado en {path}")
        print(f"\nRevisión rápida del contenido (primeros 1000 chars):")
        snippet = result['content'][:1000].decode('utf-8', errors='replace')
        print("---")
        print(snippet)
        print("---")
        print(f"\n✓ Test exitoso. Si ves 'xbrl' o 'xhtml' en el snippet → es iXBRL.")
        print(f"  Ahora puedes ejecutar: python download_ixbrl.py run")
    else:
        print(f"Mensaje    : {result['message']}")
        print(f"\n✗ Test fallido. Antes de seguir hay que diagnosticar.")
        print(f"  Causas comunes:")
        print(f"  - API key no autorizada para Document API")
        print(f"  - El documento específico no está disponible")
        print(f"  - Rate limit ya alcanzado")


def run_download():
    """Descarga todos los documentos del manifest que no estén ya en caché."""
    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(f"Falta {INPUT_MANIFEST}")

    manifest = pd.read_csv(INPUT_MANIFEST)
    manifest = manifest[manifest["has_document_link"] == 1].copy()
    print(f"\nManifest: {len(manifest):,} documentos a procesar")

    # Filtrar los que ya están cacheados
    manifest["cached"] = manifest["document_id"].apply(is_cached)
    n_cached = manifest["cached"].sum()
    pending = manifest[~manifest["cached"]].copy()

    print(f"Ya en caché   : {n_cached:,}")
    print(f"Pendientes    : {len(pending):,}")

    if len(pending) == 0:
        print("\nTodo en caché. Para ver status: python download_ixbrl.py status")
        return

    client = DocAPIClient()
    log_rows = []

    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="iXBRL download"):
        doc_id = row["document_id"]
        result = client.fetch_document(doc_id)

        # Si OK, guardar al caché
        if result["status"] == "ok" and result["content"]:
            doc_cache_path(doc_id).write_bytes(result["content"])

        log_rows.append({
            "frn": row["frn"],
            "ch_company_number": row["ch_company_number"],
            "document_id": doc_id,
            "filing_date": row.get("filing_date", ""),
            "status": result["status"],
            "http_status": result["http_status"],
            "content_type": result.get("content_type") or "",
            "size_kb": len(result["content"]) / 1024 if result["content"] else 0,
            "message": result["message"],
        })

    log_df = pd.DataFrame(log_rows)
    # Append al log existente si existe
    if OUT_LOG.exists():
        old = pd.read_csv(OUT_LOG)
        log_df = pd.concat([old, log_df], ignore_index=True)
    log_df.to_csv(OUT_LOG, index=False)

    print(f"\n=== RESULTADOS ===")
    print(log_df["status"].value_counts().to_string())
    print(f"\n→ {OUT_LOG}")
    print(f"→ {CACHE_DIR}")


def run_status():
    """Muestra cuántos documentos están en caché actualmente."""
    if not INPUT_MANIFEST.exists():
        print(f"Falta {INPUT_MANIFEST}")
        return

    manifest = pd.read_csv(INPUT_MANIFEST)
    manifest = manifest[manifest["has_document_link"] == 1].copy()

    total = len(manifest)
    manifest["cached"] = manifest["document_id"].apply(is_cached)
    n_cached = manifest["cached"].sum()

    cached_files = list(CACHE_DIR.glob("*.xhtml"))
    total_size_mb = sum(p.stat().st_size for p in cached_files) / (1024 * 1024)

    print(f"\nManifest total       : {total:,} docs")
    print(f"En caché             : {n_cached:,} ({n_cached/total:.1%})")
    print(f"Pendientes           : {total - n_cached:,}")
    print(f"\nArchivos en {CACHE_DIR}:")
    print(f"  Cantidad           : {len(cached_files):,}")
    print(f"  Tamaño total       : {total_size_mb:.1f} MB")

    if OUT_LOG.exists():
        log_df = pd.read_csv(OUT_LOG)
        print(f"\nLog de descargas:")
        print(log_df["status"].value_counts().to_string())


# ==============================================================================
# CLI
# ==============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["test", "run", "status"])
    args = p.parse_args()

    if args.command == "test":
        run_test()
    elif args.command == "run":
        run_download()
    elif args.command == "status":
        run_status()


if __name__ == "__main__":
    main()
