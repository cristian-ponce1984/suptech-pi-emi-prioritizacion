"""
filter_raisps.py
=================
Excluye RAISPs del fca_enriched.csv antes del matching.

Justificación metodológica (para el TFM):
- Los RAISPs operan bajo un régimen regulatorio sustancialmente más ligero
  que las PI/EMI (sin requisitos de capital, alcance limitado a AIS).
- El universo del modelo se restringe a las cuatro categorías PSD2/EMD
  con régimen prudencial (API, SPI, AEMI, SEMI), siendo este el alcance
  declarado del trabajo desde el Hito 1.

USO:
    python filter_raisps.py
"""

from pathlib import Path
import pandas as pd

INPUT = Path("data/fca_enriched.csv")
OUTPUT = Path("data/fca_enriched.csv")  # sobrescribe
BACKUP = Path("data/fca_enriched_with_raisps.csv")  # backup antes del filtro

df = pd.read_csv(INPUT, low_memory=False)
total = len(df)

# Hacer backup
df.to_csv(BACKUP, index=False)
print(f"Backup creado: {BACKUP}")

# Filtrar: eliminar RAISPs
mask_raisp = df["license_type"] == "OTHER"
n_raisp = mask_raisp.sum()
df_clean = df[~mask_raisp].copy()

print(f"\nUniverso original          : {total:,}")
print(f"RAISPs excluidos           : {n_raisp:,}")
print(f"Universo final (PI + EMI)  : {len(df_clean):,}")

# Verificar que ya no quedan license_type=OTHER
assert (df_clean["license_type"] == "OTHER").sum() == 0, "Quedaron OTHER"

# Mostrar distribución final
print("\n--- Distribución final por license_type × status_group ---")
print(pd.crosstab(df_clean["license_type"], df_clean["status_group"], margins=True))

df_clean.to_csv(OUTPUT, index=False)
print(f"\nGuardado: {OUTPUT}")
