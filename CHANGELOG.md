# Notas de versión

## 1.0.0 — PaySim temporal AutoML + FastAPI + Observabilidad (2026-12-02)

### Incluido

- Validación y análisis del dataset PaySim: 6.362.620 transacciones, 11 columnas, pasos 1–743.
- Partición temporal según la consigna: referencia hasta `step=400`, producción simulada desde `step=401`.
- Pipeline reproducible con ingeniería de features y preprocesamiento ajustado solo con train.
- AutoML Optuna con 12 trials entre regresión logística, Random Forest e HistGradientBoosting; selección temporal por PR-AUC.
- Métricas de validación y holdout, umbral, matrices de confusión, pipeline serializado en `app/best_model.pkl` y Model Card.
- API FastAPI con `/predict`, `/predict/batch`, `/health`, `/model/info`, `/metrics` y detección de drift por petición.
- Métricas Prometheus (`prediction_requests_total`, `prediction_drift_total`, `prediction_fraud_total`, `prediction_latency_seconds`).
- Dashboard Grafana provisionado (`Dashboards > Metrics`, refresh 5 s) y configuración Prometheus con scrape cada 5 s.
- Reportes Evidently AI de Data Drift por periodo y servicio web con selector de proyecto/periodo.
- Docker Compose con API, Evidently, Prometheus y Grafana; Dockerfiles para API y Evidently.
- CI/CD con GitHub Actions: lint, tests, build de imagen, push a DockerHub y webhook de OnRender.
- Infraestructura como código en `render.yaml`, gestión de tráfico de ejemplo y 16 tests automatizados.

### Resultados del holdout temporal (PaySim simulado)

| Filas | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Umbral |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 575.590 | 0,999997 | 0,99999998 | 1,000000 | 0,875268 | 0,933486 | 0,617312 |

### Publicación remota

- Experimentos en [MLflow/DagsHub Proyecto 4](https://dagshub.com/0DaikiHajime0/Proyecto-4/experiments); [run del mejor modelo](https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow/#/experiments/0/runs/fb5c9ac73f0341e4a5fa7d43d9708072) con parámetros, métricas, artefactos y modelo registrado (`paysim-fraud-detector`, versión 1).
- Imagen de la API publicada en [DockerHub](https://hub.docker.com/r/daikihajime/paysim-fraud-api): `daikihajime/paysim-fraud-api:1.0.0` y `:latest`.
- Imagen del servidor Evidently publicada: `daikihajime/paysim-evidently:1.0.0`.
- Evidencias visuales en `monitoring/evidence/`: Grafana, Prometheus, Evidently y MLflow.
- Dataset PaySim disponible localmente en `data/raw/` (excluido de Git) y `.env` apuntando al Proyecto 4.
- Blueprint `render.yaml` actualizado para desplegar la imagen preconstruida en OnRender.
- `Dockerfile` y servidor Evidently adaptados para `$PORT` y endpoint `/metrics` de Prometheus.
- Los resultados son evaluación temporal offline sobre una simulación; no representan tráfico financiero online real.
