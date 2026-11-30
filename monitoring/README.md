# Monitoreo y evidencias

Esta carpeta contiene la configuración y los scripts para demostrar el monitoreo del sistema y de los datos.

## Componentes

| Componente | URL local | Credenciales |
| --- | --- | --- |
| API FastAPI | http://localhost:8000/docs | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | `admin` / `admin` |
| Evidently AI | http://localhost:8080 | — |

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

## Evidencias visuales esperadas

- `grafana-metrics.png`: gauges y serie temporal con refresh 5 s.
- `prometheus-query.png`: resultado de las consultas anteriores.
- `evidently-data-drift.png`: reporte *Report: Data drifts* con histogramas Reference/Current, test de Wasserstein y drift score.
- `mlflow-run.png`: run del modelo con métricas y artefactos.

Los reportes HTML de Evidently ya están generados en `reports/evidently/`; el servicio web solo los sirve. Para regenerarlos:

```bash
python monitoring/generate_evidently_reports.py
```

## Alertas y criterio

- Drift por petición: `|z| > 4` frente a la media/desviación de `app/reference_stats.json`, o categoría de `type` no vista.
- Drift de periodo: PSI >= 0,2 en `reports/data_drift_report.json`.
- Rendimiento: PR-AUC, precision, recall y prevalencia por ventanas de 24 steps en `reports/data_drift_report.json`.
