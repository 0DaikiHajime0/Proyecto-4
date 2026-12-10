# Detección de fraude PaySim — Proyecto Final Curso IV (MLE)

[![CI/CD](https://github.com/0DaikiHajime0/Proyecto-4/actions/workflows/ci.yml/badge.svg)](https://github.com/0DaikiHajime0/Proyecto-4/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/0DaikiHajime0/Proyecto-4)](https://github.com/0DaikiHajime0/Proyecto-4/releases/tag/v1.0.0)
[![DockerHub](https://img.shields.io/docker/v/daikihajime/paysim-fraud-api?label=DockerHub)](https://hub.docker.com/r/daikihajime/paysim-fraud-api)
[![API en vivo](https://img.shields.io/badge/API%20en%20vivo-OnRender-brightgreen)](https://paysim-fraud-api-wzgo.onrender.com/health)

Clasificación supervisada de fraude financiero sobre el dataset PaySim, con pipeline temporal reproducible, API FastAPI, registro de experimentos en MLflow/DagsHub y stack completo de observabilidad (Prometheus + Grafana + Evidently AI).

**API en vivo:** https://paysim-fraud-api-wzgo.onrender.com/docs#/

---

## Guía rápida para el docente (recursos de evaluación)

| Qué evaluar | Dónde |
| --- | --- |
| Problema, features, arquitectura y conclusiones (secciones a–e) | Este `README.md` |
| API desplegada (probar `/predict` interactivo) | https://paysim-fraud-api-wzgo.onrender.com/docs#/ |
| Health check del servicio | https://paysim-fraud-api-wzgo.onrender.com/health |
| Experimentos (MLflow/DagsHub) | https://dagshub.com/0DaikiHajime0/Proyecto-4/experiments |
| Run del mejor modelo (MLflow) | https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow/#/experiments/0/runs/fb5c9ac73f0341e4a5fa7d43d9708072 |
| Imagen Docker publicada | https://hub.docker.com/r/daikihajime/paysim-fraud-api |
| Model Card | `MODEL_CARD.md` |
| Evidencias de monitoreo (Grafana, Prometheus, Evidently, MLflow) | `monitoring/evidence/` |
| Reportes de drift y métricas | `reports/` (`production_metrics.json`, `data_drift_report.json`, `evidently/`) |
| Notebook de exploración (EDA) | `notebooks/01_eda_paysim.ipynb` |
| Data Lake / versionado de datos (DVC) | `data/raw/*.dvc` + remoto `datalake/` (sección *Data Lake*) |
| Alertas (Prometheus / Alertmanager) | `monitoring/prometheus/alerts.yml` · `http://localhost:9093` |
| Licencia | `LICENSE` (MIT) |
| Reproducir localmente | sección *Puesta en marcha* (`docker compose up --build -d`) |

> Atajo: `POST /predict` con el ejemplo de la sección **b** devuelve `label: "FRAUDE"`.

---

## a. Problema de ML y diagrama de flujo del proyecto

**Problema:** predecir si una transacción financiera es fraudulenta (`isFraud = 1`) a partir de su importe, tipo de operación y saldos de origen/destino. Es un problema **supervisado de clasificación binaria** con clases fuertemente desbalanceadas (prevalencia global de fraude: 0,129 %).

**Partición temporal (sin fuga de información):**

| Periodo | `step` | Uso |
| --- | --- | --- |
| Referencia / entrenamiento | 1 – 400 | AutoML, selección de umbral y referencia de drift |
| └ Entrenamiento interno | 1 – 300 | Ajuste de hiperparámetros (Optuna) |
| └ Validación interna | 301 – 400 | Selección del mejor modelo y del umbral |
| Producción simulada | 401 – 743 | Evaluación final y monitoreo de drift |

```mermaid
flowchart LR
    A[CSV PaySim 6.36M filas] --> B[Validación de esquema]
    B --> C[Partición temporal step<=400 / >400]
    C --> D[Feature engineering + imputación + OneHot]
    D --> E[AutoML Optuna: LR / RF / HGB]
    E --> F[MLflow DagsHub: métricas, artefactos y registro]
    F --> G[app/best_model.pkl + metadata.json + reference_stats.json]
    G --> H[FastAPI /predict y /predict/batch]
    H --> I[Prometheus /metrics]
    I --> J[Grafana: Dashboards > Metrics, refresh 5s]
    C --> K[Evidently AI: Data Drift por periodo]
    H --> L[Drift por petición -> prediction_drift_total]
```

---

## b. Diccionario de features (contrato de `/predict`)

`POST /predict` acepta un objeto JSON con los campos siguientes. Todos los importes y saldos deben ser `float >= 0`.

| Campo | Tipo | Obligatorio | Descripción |
| --- | --- | --- | --- |
| `type` | string enum | Sí | `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER` (también acepta alias con guion, p. ej. `CASH-OUT`) |
| `amount` | float | Sí | Importe de la transacción en moneda local |
| `nameOrig` | string | Sí | ID de la cuenta de origen (solo se usa para validar esquema; **no** es feature del modelo) |
| `oldbalanceOrg` | float | Sí | Saldo de origen antes de la transacción |
| `newbalanceOrig` | float | Sí | Saldo de origen después de la transacción |
| `nameDest` | string | Sí | ID del destino; se deriva `isMerchantDest` si empieza por `M` |
| `oldbalanceDest` | float | Sí | Saldo de destino antes de la transacción |
| `newbalanceDest` | float | Sí | Saldo de destino después de la transacción |
| `step` | int (1-744) | No | Hora de la simulación; por defecto `null` |
| `isFlaggedFraud` | int (0/1) | No | Regla de negocio; por defecto `0`. Excluido del modelo |

**Features derivadas calculadas por el pipeline** (`src/fraud_detection/features/build.py`):

| Feature | Fórmula | Intuición |
| --- | --- | --- |
| `errorBalanceOrig` | `oldbalanceOrg - amount - newbalanceOrig` | Inconsistencia contable en el origen |
| `errorBalanceDest` | `oldbalanceDest + amount - newbalanceDest` | Inconsistencia contable en el destino |
| `ratioAmountOrig` | `amount / (oldbalanceOrg + 1e-5)` | Porcentaje del saldo que se intenta vaciar |
| `isMerchantDest` | `nameDest.startswith("M")` | Destino comerciante vs. cliente |
| `type_*` | One-Hot Encoding de `type` | Codificación categórica sin orden artificial |

Se excluyen `nameOrig`, `nameDest` (IDs), `isFraud` (target) e `isFlaggedFraud` (fuga de reglas).

**Ejemplo de consulta:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "step": 401,
    "type": "TRANSFER",
    "amount": 125822.44,
    "nameOrig": "C675569506",
    "oldbalanceOrg": 125822.44,
    "newbalanceOrig": 0.0,
    "nameDest": "C631063987",
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
    "isFlaggedFraud": 0
  }'
```

Respuesta:

```json
{
  "fraud_probability": 0.838786,
  "prediction": 1,
  "label": "FRAUDE",
  "threshold": 0.6173116834545579,
  "model_name": "random_forest",
  "drift_detected": false,
  "drift_reasons": []
}
```

Otros endpoints: `GET /health`, `GET /model/info`, `POST /predict/batch`, `GET /metrics` y la documentación interactiva en `http://localhost:8000/docs`.

---

## c. Flujo End-to-End, Arquitectura y Best Model

```mermaid
flowchart TB
    subgraph Local / CI
        GIT[Git + GitHub Flow] --> GH[GitHub Actions: lint, tests, build, push, webhook]
        CSV[Dataset PaySim fuera de Git] --> CLI[CLI fraud-detection]
        CLI --> MLF[MLflow en DagsHub]
    end
    subgraph Artefacto
        PKL[app/best_model.pkl] --> API[FastAPI]
        META[app/metadata.json] --> API
        REF[app/reference_stats.json] --> API
    end
    subgraph Despliegue
        API --> PROM[Prometheus 9090]
        PROM --> GRA[Grafana 3000]
        API --> EVID[Evidently 8080]
        API --> RENDER[OnRender / DockerHub]
    end
```

**Best model seleccionado:** `RandomForestClassifier` con hiperparámetros elegidos por Optuna (12 trials) usando PR-AUC en validación temporal:

| Parámetro | Valor |
| --- | --- |
| `n_estimators` | 200 |
| `max_depth` | `None` |
| `min_samples_leaf` | 7 |
| `max_samples` | 0.6394 |
| `class_weight` | `balanced_subsample` |
| `threshold` | 0.6173 (maximiza F1 en steps 301-400) |

**Justificación:** exploró 3 familias (regresión logística, Random Forest e HistGradientBoosting). La regresión logística alcanzó PR-AUC ≈ 0,63 en validación, mientras que los modelos de árboles alcanzaron ≈ 1,0. Se eligió Random Forest por su PR-AUC máximo, robustez ante interacciones no lineales entre saldos y por no requerir escalado obligatorio; el umbral se calibró en el periodo 301-400 y **nunca** con el periodo de producción.

**Resultados (periodo 401-743, 575.590 filas):**

| Métrica | Valor |
| --- | --- |
| PR-AUC | 0,999997 |
| ROC-AUC | 0,99999998 |
| Precision | 1,0000 |
| Recall | 0,8753 |
| F1 | 0,9335 |
| Falsos positivos | 0 |
| Falsos negativos | 466 |

El pipeline completo (feature builder → preprocessor → classifier) se serializa en `app/best_model.pkl`, de modo que la API aplica exactamente la misma transformación que en entrenamiento.

---

## d. Stack Tecnológico y Estrategia MLOps/DevOps

| Necesidad | Herramienta | Evidencia en el repo |
| --- | --- | --- |
| Control de versiones | Git / GitHub (rama `main`, tag `v1.0.0` y release) | `origin`, `.github/workflows/ci.yml` |
| Gestión del artefacto | `app/best_model.pkl`, `app/metadata.json`, `app/reference_stats.json` e imagen DockerHub | `app/` y `docker.io/daikihajime/paysim-fraud-api:1.0.0` |
| Entrenamiento y experimentos | scikit-learn, Optuna, MLflow | `src/fraud_detection/modeling/train.py` |
| IaC y despliegue | `docker-compose.yml`, `render.yaml` (OnRender, imagen preconstruida) | raíz del repo |
| Librerías y servicios | FastAPI, Uvicorn, Pydantic, Docker, DockerHub, OnRender | `Dockerfile`, `Dockerfile.evidently` |
| CI/CD | GitHub Actions (lint, tests, build, push DockerHub, webhook OnRender) | `.github/workflows/ci.yml` |
| Métricas de modelo | PR-AUC, ROC-AUC, precision, recall, F1, matriz de confusión por ventana de 24 steps | `reports/production_metrics.json`, `reports/data_drift_report.json` |
| Métricas de aplicación | `prediction_requests_total`, `prediction_drift_total`, `prediction_fraud_total`, `prediction_latency_seconds`, `process_cpu_seconds_total` | `/metrics` |
| Visualización | Prometheus, Grafana, Evidently AI | `monitoring/` y `reports/evidently/` |

**Imagen publicada en DockerHub:** [`daikihajime/paysim-fraud-api:1.0.0`](https://hub.docker.com/r/daikihajime/paysim-fraud-api)

```bash
docker pull daikihajime/paysim-fraud-api:1.0.0
docker run --rm -p 8000:8000 daikihajime/paysim-fraud-api:1.0.0
```

**Evidencia de experimentación (MLflow):** [Experimentos en DagsHub / Proyecto 4](https://dagshub.com/0DaikiHajime0/Proyecto-4/experiments) · [Run del mejor modelo](https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow/#/experiments/0/runs/fb5c9ac73f0341e4a5fa7d43d9708072). En el run se registran hiperparámetros, métricas de validación y producción, `best_model.pkl`, metadatos, predicciones, la tabla de trials de Optuna y el modelo en el registro (`paysim-fraud-detector`, versión 1). El run puede republicarse sin reentrenar con `python scripts/publish_mlflow_run.py`.

**Evidencias visuales y cómo reproducirlas:**

1. **Grafana** — `Dashboards > Metrics`, panel *Metrics*, refresh `5s`, gauges de `prediction_drift_total`, `prediction_requests_total` y `process_cpu_seconds_total` con `instance="host.docker.internal:8000", job="fastapi"`. Config provisionada en `monitoring/grafana/`. Acceso: `http://localhost:3000` (`admin` / `admin`). Evidencia: `monitoring/evidence/grafana-metrics.png`.
2. **Prometheus** — consultas `prediction_requests_total{instance="host.docker.internal:8000",job="fastapi"}` y `prediction_drift_total{instance="host.docker.internal:8000",job="fastapi"}` en `http://localhost:9090`. Config: `monitoring/prometheus/prometheus.yml` (scrape cada 5 s). Evidencia: `monitoring/evidence/prometheus-query.png`.
3. **Evidently AI** — `http://localhost:8080` muestra *Report: Data drifts* con selector de proyecto (`paysim-fraud`) y periodos (`401-500`, `501-600`, `601-743`). HTMLs generados en `reports/evidently/`, con histogramas Reference vs. Current, test de Wasserstein y scores por feature. El reporte agregado está en `reports/evidently_data_drift.html`. Evidencia: `monitoring/evidence/evidently-data-drift.png`.
4. **MLflow/DagsHub** — run productivo con métricas, artefactos y modelo registrado. Evidencia: `monitoring/evidence/mlflow-run.png`.

### Alertas (Prometheus + Alertmanager)

- Reglas en `monitoring/prometheus/alerts.yml`: `ApiDown`, `EvidentlyDown`, `HighDriftRate`, `HighFraudRate`, `HighPredictionLatencyP95`.
- Prometheus evalúa las reglas cada 5 s y las envía a Alertmanager (`http://localhost:9093`).
- Config en `monitoring/alertmanager/alertmanager.yml` (receptor `default`; para enviar a email/Slack/Webhook solo se cambia el receiver).

### Data Lake y versionado de datos (DVC)

- El dataset crudo se versiona con DVC: `data/raw/PS_20174392719_1491204439457_log.csv.dvc` (solo el puntero va a Git; el CSV de ~493 MB no).
- Remoto por defecto `storage` → `./datalake/` (almacenamiento local, ignorado por Git). Comandos: `dvc pull`, `dvc push`, `dvc data status`.
- Para usar un Data Lake S3/MinIO, se reconfigura el remoto:

```bash
dvc remote add -d s3 s3://paysim/dvc
dvc remote modify s3 endpointurl http://localhost:9000   # MinIO u otro S3-compatible
dvc remote modify s3 access_key_id <ACCESS_KEY>
dvc remote modify s3 secret_access_key <SECRET_KEY>
dvc push
```

> Nota: MinIO retiró sus imágenes de Docker Hub; el remoto DVC funciona con cualquier servicio S3-compatible (MinIO, Ceph, S3, etc.).

### Notebook EDA

- `notebooks/01_eda_paysim.ipynb`: desbalance de clases, tasa de fraude por tipo, distribución de importes y prevalencia por bloques de `step`.
- Usa `PAYSIM_DATA_PATH` para el CSV; si no está disponible, recurre a los reportes en `reports/`. Instalar extras: `pip install -e ".[dev]"`.

**Despliegue en OnRender — API en vivo:** [`https://paysim-fraud-api-wzgo.onrender.com/docs#/`](https://paysim-fraud-api-wzgo.onrender.com/docs#/)

| Recurso | URL |
| --- | --- |
| Health check | https://paysim-fraud-api-wzgo.onrender.com/health |
| Documentación interactiva | https://paysim-fraud-api-wzgo.onrender.com/docs#/ |
| Info del modelo | https://paysim-fraud-api-wzgo.onrender.com/model/info |

El servicio se creó como *Web Service* con la imagen pública `docker.io/daikihajime/paysim-fraud-api:1.0.0` (plan Free, health check `/health`, puerto `8000`). El blueprint `render.yaml` del repo permite recrearlo con un clic:

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/0DaikiHajime0/Proyecto-4)

> En el plan Free la instancia se suspende por inactividad; la primera petición tras un periodo sin tráfico puede tardar ~50 s en responder.

**Puesta en marcha:**

```bash
python -m venv .venv
.\.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
# Copiar .env.example a .env y completar PAYSIM_DATA_PATH y credenciales DagsHub
make validate && make prepare && make train && make evaluate && make monitor
make api                          # API local en http://localhost:8000
python monitoring/send_traffic.py # Genera tráfico para ver los gauges en Grafana
docker compose up --build -d      # Stack completo: API + Prometheus + Grafana + Evidently
```

> En Windows sin `make`, ejecutar los comandos equivalentes de la CLI: `python -m fraud_detection.cli validate-data`, `prepare-data`, `train --automl`, `evaluate`, `monitor --evidently`.

**Versionado:** release/tag `v1.0.0`. El repositorio es nuevo, por lo que no aplica la versión `3.0.0` indicada para repos reutilizados.

---

## e. Conclusiones

- El modelo Random Forest con umbral calibrado detecta fraude con PR-AUC ≈ 1,0 incluso en un periodo posterior nunca visto; en producción simulada no generó falsos positivos y recuperó el 87,5 % de los fraudes.
- La partición temporal es crítica: el `step` se comporta como un reloj y permite validar sin fuga; el periodo 401-743 se usó solo para evaluación y monitoreo.
- El PSI entre referencia y producción fue bajo en todas las features (< 0,013), pero la prevalencia de fraude pasó de 0,064 % a 0,625 % (~10x) y las ventanas 713-743 llegaron a 6,3 %. Por ello el monitoreo combina drift no supervisado, rendimiento por ventana y contadores en tiempo real: una distribución estable de features no implica riesgo estable.
- La detección de drift por petición (z-score sobre `reference_stats.json`) alimenta `prediction_drift_total`, complementando los reportes Evidently de periodo completo.
- El despliegue quedó automatizado: GitHub Actions valida, prueba y construye; Docker Compose reproduce localmente el mismo stack que OnRender; Grafana y Prometheus permiten operar el servicio con refresh de 5 segundos.
- Limitación: el dataset es una simulación y los saldos posteriores pueden no estar disponibles en scoring en tiempo real; en un sistema real habría que usar features de ventana por cuenta y reentrenar periódicamente con etiquetas frescas.
