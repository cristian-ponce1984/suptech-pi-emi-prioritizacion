"""
test_ixbrl_sample.py
=====================
Test rápido sobre 5 documentos aleatorios distintos del manifest para validar
que el fix del Accept header funciona para más que el doc del test inicial.

USO
---
    python test_ixbrl_sample.py
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CH_API_KEY = os.getenv("CH_API_KEY", "")
DOC_API_BASE = "https://document-api.company-information.service.gov.uk"
MANIFEST = Path("data/ixbrl_manifest.csv")

if not CH_API_KEY:
    print("ERROR: falta CH_API_KEY en .env")
    sys.exit(1)

if not MANIFEST.exists():
    print(f"ERROR: falta {MANIFEST}")
    sys.exit(1)

# Cargar manifest y tomar 5 aleatorios
df = pd.read_csv(MANIFEST)
df = df[df["has_document_link"] == 1].copy()
sample = df.sample(n=5, random_state=42)

print(f"\n=== TEST DE 5 DOCUMENTOS ALEATORIOS ===\n")

session = requests.Session()
session.auth = (CH_API_KEY, "")
headers = {
    "Accept": "application/xhtml+xml,application/xml,text/html,application/pdf,*/*;q=0.5"
}

results = []
for idx, (_, row) in enumerate(sample.iterrows(), 1):
    doc_id = row["document_id"]
    print(f"[{idx}/5] doc_id: {doc_id}")
    print(f"        FRN: {row['frn']}  fecha: {row['filing_date']}  tipo: {row.get('description', 'n/a')[:60]}")

    url = f"{DOC_API_BASE}/document/{doc_id}/content"
    try:
        r = session.get(url, headers=headers, timeout=60, allow_redirects=True)
        ct = (r.headers.get("Content-Type") or "").lower()

        if r.status_code == 200:
            size_kb = len(r.content) / 1024
            if "pdf" in ct and "xml" not in ct and "xhtml" not in ct:
                status = "pdf_only"
            elif "xhtml" in ct or "xml" in ct or "html" in ct:
                status = "ok (iXBRL)"
            else:
                status = f"ok (otro: {ct})"
            print(f"        → {status}  HTTP={r.status_code}  CT={ct}  size={size_kb:.0f}KB")
        elif r.status_code == 406:
            print(f"        ✗ 406 Not Acceptable  CT={ct}")
            status = "406"
        else:
            print(f"        ✗ HTTP {r.status_code}  CT={ct}")
            status = f"HTTP_{r.status_code}"

        results.append({"doc_id": doc_id, "status": status,
                        "http": r.status_code, "ct": ct})

    except Exception as e:
        print(f"        ✗ Error: {e}")
        results.append({"doc_id": doc_id, "status": "error", "http": 0, "ct": ""})

    time.sleep(1)  # margen entre requests

print(f"\n=== RESUMEN ===")
ok_count = sum(1 for r in results if r["status"].startswith("ok"))
pdf_count = sum(1 for r in results if r["status"] == "pdf_only")
err_count = sum(1 for r in results if r["status"] == "406" or r["status"].startswith("HTTP") or r["status"] == "error")

print(f"  OK (iXBRL/HTML)    : {ok_count}/5")
print(f"  PDF only           : {pdf_count}/5")
print(f"  Error / 406 / 404  : {err_count}/5")

if ok_count + pdf_count >= 4:
    print(f"\n✓ Fix validado. Puedes ejecutar: python download_ixbrl.py run")
elif err_count >= 3:
    print(f"\n✗ Fix NO funciona. Sigue habiendo problema con Accept header.")
else:
    print(f"\n? Resultados mixtos. Revisar.")
