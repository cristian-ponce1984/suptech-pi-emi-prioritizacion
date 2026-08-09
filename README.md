# Modelo SupTech para la priorización supervisora de PI y EMI

Código que implementa el flujo metodológico del Trabajo Final de Máster *«Diseño de un modelo SupTech para la priorización supervisora de PI y EMI: una aplicación al registro FCA del Reino Unido»* (Máster Universitario en Finanzas y Banca, UPF Barcelona School of Management).

El proyecto integra el registro de la Financial Conduct Authority (FCA) del Reino Unido con el registro mercantil (Companies House) para construir, sobre datos públicos, un modelo de priorización supervisora de instituciones de pago (PI) y entidades de dinero electrónico (EMI). El eje metodológico es el diagnóstico y control de la fuga de información (*data leakage*) mediante medición de variables en cortes anteriores al evento, emparejamiento por comparabilidad y validación temporal.

## Aviso sobre los datos

**Este repositorio contiene únicamente código. No incluye datos.**

Los conjuntos derivados del pipeline nombran entidades reguladas reales junto con sus probabilidades de riesgo estimadas, por lo que no se distribuyen. La reproducción se realiza ejecutando el pipeline contra las API de la FCA y de Companies House con credenciales propias; los datos se descargan y se construyen localmente. El fichero `.env` con las claves está excluido del control de versiones.

## Fuentes de datos y credenciales

El pipeline requiere dos claves gratuitas:

- **FCA Financial Services Register API** — https://register.fca.org.uk/Developer/s/
- **Companies House API** (Register y Document API) — https://developer.company-information.service.gov.uk/

Copiar `.env.example` a `.env` y completar las credenciales:

```bash
cp .env.example .env
# editar .env con FCA_EMAIL, FCA_API_KEY y CH_API_KEY
```

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Los scripts asumen ejecución desde la raíz del repositorio y escriben sus salidas en el directorio `data/` (creado vacío, ignorado por Git).

## Estructura del pipeline

Los scripts están en `src/`. El flujo sigue la metodología del capítulo 4 del TFM; el **Anexo B del trabajo** contiene el mapeo detallado de cada listado a la sección que lo referencia. En orden lógico:

1. **Universo.** Depuración del universo del registro FCA (`filter_raisps.py`).
2. **Adquisición e integración.** Descarga del registro FCA, cruce con Companies House y derivación de la variable de evento (`build_dataset_step1.py`, `extract_ch_groupC.py`).
3. **Variables base (bloques A, B, C).** Licencia y permisos, dinámica de la autorización y variables societarias (`build_features_AB.py`, `integrate_groupC.py`, `build_final_dataset.py`).
4. **Bloque financiero (iXBRL).** Manifiesto, descarga y *parseo* de cuentas anuales, y construcción de variables financieras (`build_ixbrl_manifest.py`, `download_ixbrl.py`, `parse_ixbrl_facts.py`, `build_financial_features*.py`, `matched_financial_features.py`, `integrate_financial.py`). El bloque se excluye del modelo final por asimetría de cobertura entre casos y controles (sección 6.3 del TFM).
5. **Corrección de fuga temporal.** Reconstrucción de las variables del bloque C en cortes anteriores al evento y variables temporales (`rebuild_groupC_temporal*.py`, `rebuild_groupC_for_controls.py`, `temporal_features_analysis.py`).
6. **Emparejamiento por comparabilidad.** Construcción de la cohorte de casos y controles (`build_matched_cohort.py`).
7. **Modelos y métricas.** Modelos base y finales (regresión logística y *random forest*), reconstrucción del índice de gobernanza por componentes principales, análisis SHAP, y cálculo de Gini y KS (`build_baseline*.py`, `build_model_*.py`, `build_matched_model_*.py`, `compute_gini_ks_metrics.py`).
8. **Priorización.** Generación de la lista de priorización supervisora (`build_model_v3_prioritization.py`).

Los ficheros `check_selection_bias.py`, `diagnose_master_v5.py`, `inspect_tags.py` y `test_ixbrl_sample.py` son utilidades de diagnóstico y prueba.

## Licencia

Pendiente de definir. Sin un fichero de licencia, el código queda por defecto como «todos los derechos reservados», lo que impide su reutilización; para un repositorio de reproducibilidad conviene una licencia de código abierto (por ejemplo, MIT). Añádela antes de difundir el repositorio.

## Cómo citar

Ponce, C. (2026). *Diseño de un modelo SupTech para la priorización supervisora de PI y EMI: una aplicación al registro FCA del Reino Unido* [Trabajo Final de Máster]. Máster Universitario en Finanzas y Banca, UPF Barcelona School of Management.

## Aviso

Las opiniones y los desarrollos de este repositorio son responsabilidad del autor a título personal y no representan la posición de ninguna institución.
