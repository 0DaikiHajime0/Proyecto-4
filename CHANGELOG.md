# Notas de versión

## 1.0.0 — PaySim temporal AutoML + FastAPI + Observabilidad (2026-11-30)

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

- Run del mejor modelo en [MLflow/DagsHub](https://dagshub.com/0DaikiHajime0/Proyecto-3.mlflow/#/experiments/0/runs/9a605f13655c499d86fd1f9410167855) con parámetros, métricas, artefactos y modelo registrado (`paysim-fraud-detector`, versión 1).
- Los resultados son evaluación temporal offline sobre una simulación; no representan tráfico financiero online real.
