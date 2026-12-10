# Monitoreo y evidencias

Esta carpeta contiene la configuración y los scripts para demostrar el monitoreo del sistema y de los datos.

## Componentes

| Componente | URL local | Credenciales |
| --- | --- | --- |
| API FastAPI | http://localhost:8000/docs | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | `admin` / `admin` |
| Evidently AI | http://localhost:8080 | — |
| MLflow/DagsHub (experimentos) | https://dagshub.com/0DaikiHajime0/Proyecto-4/experiments | — |
| MLflow (UI de runs) | https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow | token de DagsHub |

Prometheus recolecta métricas de la API (`job="fastapi"`), del servidor Evidently (`job="evidently"`, endpoint `/metrics`) y de sí mismo.

## Flujo de evidencias

1. Levantar el stack: `docker compose up --build -d` (o `make stack`).
2. Generar tráfico realista: `python monitoring/send_traffic.py --rows 60`.
3. En Grafana abrir `Dashboards > Metrics`; el dashboard se refresca cada 5 s y muestra:
   - `prediction_requests_total`
   - `prediction_drift_total`
   - `process_cpu_seconds_total`
   - tasa de peticiones (`rate(prediction_requests_total[1m])`).
4. En Prometheus ejecutar:
   - `prediction_requests_total{instance="host.docker.internal:8000",job="fastapi"}`
   - `prediction_drift_total{instance="host.docker.internal:8000",job="fastapi"}`
   - `process_cpu_seconds_total{instance="host.docker.internal:8000",job="fastapi"}`
5. En Evidently abrir `http://localhost:8080` y alternar proyecto (`paysim-fraud`) y periodos (`401-500`, `501-600`, `601-743`).

## Evidencias visuales

Las capturas están en `monitoring/evidence/` y se generaron contra el stack local:

- `grafana-metrics.png`: gauges `prediction_requests_total=61`, `prediction_drift_total=11` y `process_cpu_seconds_total=10.7 s`, con refresh 5 s.
- `prometheus-query.png`: series temporales de `prediction_requests_total` y `prediction_drift_total` para `instance="host.docker.internal:8000", job="fastapi"`.
- `evidently-data-drift.png`: reporte *Report: Data drifts* con selector de proyecto/periodo, histogramas Reference/Current, test de Wasserstein y drift score.
- `mlflow-run.png`: run `random_forest` con métricas, parámetros y modelo registrado (`paysim-fraud-detector`, versión 1).

Los reportes HTML de Evidently ya están generados en `reports/evidently/`; el servicio web solo los sirve. Para regenerarlos:

```bash
python monitoring/generate_evidently_reports.py
```

## Alertas y criterio

- Drift por petición: `|z| > 4` frente a la media/desviación de `app/reference_stats.json`, o categoría de `type` no vista.
- Drift de periodo: PSI >= 0,2 en `reports/data_drift_report.json`.
- Rendimiento: PR-AUC, precision, recall y prevalencia por ventanas de 24 steps en `reports/data_drift_report.json`.
