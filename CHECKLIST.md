# Checklist de estado del Proyecto 4 - PaySim Fraud Detection

> Auditoría del repositorio frente a `Context.md`.
> Fecha: 2026-12-02 · Rama: `main` · Commit: `2e7f3ce` · Versión declarada: `1.0.0`.
> Leyenda: `[x]` existe / funciona · `[ ]` falta o no está verificado · `[~]` parcial.

---

## 0. Resumen ejecutivo

| Área | Estado | Comentario |
| --- | --- | --- |
| Código ML, API y monitoreo | `[x]` | Implementado y con pruebas. |
| Documentación README / Model Card / CHANGELOG | `[x]` | Completa según secciones a-e. |
| Entorno local e instalación | `[x]` | Python 3.11.9, dependencias y paquete instalados. |
| Tests y lint | `[x]` | 16 tests pasan; `ruff` sin errores. |
| Tag/release `1.0.0` en GitHub | `[x]` | Tag `v1.0.0` y release creados. |
| Imagen Docker construida y publicada | `[x]` | `daikihajime/paysim-fraud-api:1.0.0` y `:latest` en DockerHub. |
| Contenedores levantados | `[x]` | API, Evidently, Prometheus y Grafana corriendo con `docker compose`. |
| Despliegue en OnRender | `[x]` | Live en https://paysim-fraud-api-wzgo.onrender.com (`/health` OK). |
| MLflow/DagsHub del Proyecto 4 | `[x]` | Run `fb5c9ac73f0341e4a5fa7d43d9708072` y modelo registrado v1 en `Proyecto-4.mlflow`. |
| Dataset crudo PaySim en el repo | `[x]` | CSV en `data/raw/` (ignorado por Git) y `.env` apuntando al Proyecto 4. |
| Data Lake / almacenamiento de objetos | `[ ]` | No implementado (S3/MinIO/GCS ni DVC remoto). Opcional según `Context.md`. |
| Notebooks / Jupyter | `[ ]` | No hay archivos `.ipynb`. Opcional. |
| Evidencias visuales de monitoreo | `[x]` | Capturas en `monitoring/evidence/` (Grafana, Prometheus, Evidently, MLflow). |

**Estado:** todos los requisitos obligatorios de `Context.md` están cubiertos, incluido el despliegue público en OnRender (`https://paysim-fraud-api-wzgo.onrender.com`). Data Lake y notebooks son opcionales y no bloquean la entrega.

---

## 1. Instalación y entorno local

- [x] Repositorio Git inicializado y rama `main` con seguimiento de `origin/main`.
- [x] Entorno virtual `.venv` creado.
- [x] Python `3.11.9` en el entorno virtual.
- [x] Dependencias instaladas desde `requirements.txt`.
- [x] Paquete editable `fraud-detection-mle4==1.0.0` instalado.
- [x] CLI `fraud-detection` operativa (`validate-data`, `prepare-data`, `train`, `evaluate`, `monitor`, `explain`, entre otros).
- [x] `ruff check src app tests monitoring` → `All checks passed!` (revalidado 2026-12-02).
- [x] `pytest -q` → `16 passed` en 145,31 s (revalidado 2026-12-02).
- [x] Docker Engine `29.8.0` instalado.
- [x] Docker Compose `v5.5.1` instalado.
- [~] `make` no está disponible en Windows; el `Makefile` solo funciona con `make` (Git Bash/MSYS/WSL). Usar directamente `docker compose` y la CLI.
- [x] Stack completo ejecutado con `docker compose up --build -d`.
- [x] Imágenes locales `paysim-fraud-api:1.0.0` y `paysim-evidently:1.0.0` construidas.
- [x] Contenedores en ejecución: API, Evidently, Prometheus y Grafana.
- [x] API validada: `GET /health` → `status=ok`, `POST /predict` → `FRAUDE` para la transacción de ejemplo.

**Cómo revalidar:**

```powershell
.\.venv\Scripts\python.exe -m ruff check src app tests monitoring
.\.venv\Scripts\python.exe -m pytest -q
docker compose up --build -d
docker compose ps
```

---

## 2. Repositorio, GitHub y versionado

- [x] Repositorio Git local con historial (`bf8f0e0` inicial y `7bf1ab0` funcional).
- [x] Remoto configurado: `https://github.com/0DaikiHajime0/Proyecto-4.git`.
- [x] Rama `main` publicada en `origin/main`.
- [x] `README.md`, `CHANGELOG.md` y `MODEL_CARD.md` presentes.
- [x] `.gitignore`, `.dockerignore`, `.gitattributes` y `.env.example` presentes.
- [x] CI declarado en `.github/workflows/ci.yml`.
- [x] Tag `v1.0.0` creado y publicado.
- [x] Release `v1.0.0` creada en GitHub.
- [x] Pull Request de cierre `release/1.0.0` → `main` documentado y fusionado (GitHub Flow).
- [x] GitHub Actions ejecutado en el tag: `quality` y `docker` en success (run `46934241981`).
- [ ] Secreto `RENDER_DEPLOY_HOOK` pendiente de configurar para el auto-deploy.
- [x] Secretos `DOCKERHUB_USERNAME` y `DOCKERHUB_TOKEN` cargados en GitHub.
- [~] La API pública de GitHub devuelve 404 para el repositorio; el acceso por Git funciona, por lo que probablemente es privado.

**Comandos pendientes:**

```powershell
git tag -a v1.0.0 -m "Release 1.0.0"
git push origin v1.0.0
gh release create v1.0.0 --title "1.0.0" --notes "PaySim + FastAPI + observabilidad"
```

---

## 3. Requisitos del `Context.md` para el README

| Requisito | Estado | Evidencia |
| --- | --- | --- |
| a. Problema de ML (supervisado - clasificación) | `[x]` | Sección a del README, con problema y prevalencia. |
| a. Diagrama de flujo del proyecto | `[x]` | Diagrama Mermaid en README. |
| b. Diccionario de features para `/predict` | `[x]` | Tabla de campos, tipos y ejemplo `curl`. |
| b. Feature engineering documentado | `[x]` | `errorBalanceOrig`, `errorBalanceDest`, `ratioAmountOrig`, `isMerchantDest`, One-Hot. |
| c. Flujo End-to-End y arquitectura | `[x]` | Diagrama de arquitectura y tabla de stack. |
| c. Best Model justificado | `[x]` | Random Forest, Optuna y métricas temporales. |
| d. Stack tecnológico y estrategia MLOps/DevOps | `[x]` | Tabla de herramientas y evidencias. |
| d. Artefacto `.pkl` en `/app` | `[x]` | `app/best_model.pkl`, `app/metadata.json`, `app/reference_stats.json`. |
| d. IaC y despliegue | `[~]` | `render.yaml` y `docker-compose.yml` existen, pero no hay despliegue verificado. |
| d. CI/CD | `[~]` | Workflow existe; no hay evidencia de ejecución ni publicación. |
| d. Monitoreo y observabilidad | `[x]` | Prometheus, Grafana, Evidently y métricas Prometheus en la API. |
| e. Conclusiones | `[x]` | Sección e del README. |
| Partición temporal `step <= 400` / `> 400` | `[x]` | `reports/data_split.json` y código de split. |
| Versionado `1.0.0` | `[x]` | `pyproject.toml`, tag `v1.0.0` y release en GitHub. |

---

## 4. Dataset, datos y Data Lake

- [x] Validación del dataset documentada (`reports/data_validation.json`): 6.362.620 filas, 11 columnas, `step` 1-743.
- [x] Partición de referencia generada localmente (`data/interim/reference.csv`, ~453 MB).
- [x] Partición de producción generada localmente (`data/interim/production.csv`, ~45 MB).
- [x] Resumen del split (`reports/data_split.json`) y rango temporal.
- [x] CSV crudo copiado a `data/raw/PS_20174392719_1491204439457_log.csv` (~493 MB, ignorado por Git).
- [x] `.gitignore` excluye datasets pesados y conserva `.gitkeep`.
- [x] `metadata.json` registra un hash tipo DVC del dataset.
- [x] El `.env` apunta el dataset al Proyecto 4.
- [ ] No existen archivos `.dvc` ni configuración de DVC remoto (el hash es solo informativo).
- [ ] No hay Data Lake ni almacenamiento de objetos (S3, MinIO, GCS, Azure Blob). Opcional.
- [x] El README documenta `PAYSIM_DATA_PATH` y la ubicación local del CSV.
- [ ] No hay carpeta `data/production/` con datos separados por periodo; los cortes viven en `reports/evidently/`.

> Nota: el Data Lake no aparece como requisito explícito en `Context.md`, pero fue solicitado en la revisión y no está implementado.

---

## 5. Notebooks y exploración

- [ ] No hay notebooks `.ipynb` en el repositorio.
- [x] El análisis exploratorio se cubre con scripts (`profile_data`) y reportes JSON/HTML.
- [x] Hay figuras de evaluación (`reports/figures/`).

> Jupyter no es exigido por `Context.md`; si se requiere como evidencia, falta crearlo.

---

## 6. Entrenamiento y experimentación MLflow

- [x] Pipeline reproducible: ingest, split, features, train, evaluate, monitor y explain.
- [x] AutoML con Optuna (12 trials) entre regresión logística, Random Forest e HistGradientBoosting.
- [x] Selección temporal por PR-AUC en validación (`step 301-400`).
- [x] Modelo final serializado con el pipeline completo (`app/best_model.pkl`).
- [x] Metadatos completos del modelo y umbral (`app/metadata.json`).
- [x] Estadísticas de referencia para drift por petición (`app/reference_stats.json`).
- [x] Métricas de validación y holdout (`reports/production_metrics.json`).
- [x] Trials de AutoML (`reports/automl_trials.csv`).
- [x] Importancia global de features (`reports/global_feature_importance.csv`).
- [x] Model Card (`MODEL_CARD.md`).
- [x] Run ID registrado en metadatos: `fb5c9ac73f0341e4a5fa7d43d9708072`.
- [x] Repositorio DagsHub `Proyecto-4` creado y MLflow habilitado.
- [x] `MLFLOW_TRACKING_URI` del `.env` apunta a `Proyecto-4.mlflow`.
- [x] `https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow/` responde 200 y muestra el run.
- [x] Modelo `paysim-fraud-detector` versión 1 registrado en el Proyecto 4.
- [x] Enlaces de README y CHANGELOG actualizados al Proyecto 4.
- [x] Script `scripts/publish_mlflow_run.py` para republicar el run sin reentrenar.
- [~] No hay `mlruns/` ni `mlflow.db` locales; el tracking vive en DagsHub.

---

## 7. API FastAPI

- [x] `POST /predict` con detección de drift.
- [x] `POST /predict/batch`.
- [x] `GET /health`.
- [x] `GET /model/info`.
- [x] `GET /metrics` con `prometheus_client`.
- [x] Documentación interactiva en `/docs`.
- [x] Esquemas Pydantic con validación y normalización de `type`.
- [x] Pruebas del contrato HTTP (`tests/test_api.py`, 4 tests).
- [x] Métricas: `prediction_requests_total`, `prediction_fraud_total`, `prediction_drift_total`, `prediction_latency_seconds`, `process_cpu_seconds_total`.
- [x] La API está corriendo localmente en `http://localhost:8000` dentro de Docker.
- [x] URL pública de la API: https://paysim-fraud-api-wzgo.onrender.com
- [x] Smoke test en producción: `GET /health` → `status=ok`, `/docs` → 200, `/model/info` OK y `POST /predict` → `FRAUDE` (0.8388).

---

## 8. Docker, imágenes y contenedores

- [x] `Dockerfile` para la API.
- [x] `Dockerfile.evidently` para el servidor de reportes.
- [x] `docker-compose.yml` con API, Evidently, Prometheus y Grafana.
- [x] Volúmenes y `extra_hosts` configurados.
- [x] `.dockerignore` presente.
- [x] Imagen de la API construida (`paysim-fraud-api:1.0.0`).
- [x] Imagen de Evidently construida (`paysim-evidently:1.0.0`).
- [x] Cuatro contenedores corriendo y saludables.
- [x] `docker compose up` validado de extremo a extremo.
- [x] Logs revisados; no hay errores de arranque.
- [x] El servidor Evidently expone `/metrics` y Prometheus lo marca `up`.

**Cómo construir y levantar:**

```powershell
docker compose up --build -d
docker compose ps
docker compose logs --tail=100 api
```

---

## 9. DockerHub

- [x] Imagen publicada: `daikihajime/paysim-fraud-api:1.0.0`.
- [x] Tag `latest` publicado.
- [x] Imagen de Evidently publicada: `daikihajime/paysim-evidently:1.0.0`.
- [x] El workflow contempla login y push a DockerHub.
- [x] Condición del step corregida moviendo `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` a `env` del job.

**Cómo publicar manualmente:**

```powershell
docker build -t daikihajime/paysim-fraud-api:1.0.0 .
docker push daikihajime/paysim-fraud-api:1.0.0
```

---

## 10. CI/CD

- [x] Workflow `.github/workflows/ci.yml` con jobs `quality`, `docker` y `deploy`.
- [x] `quality`: instala dependencias, ejecuta `ruff` y `pytest`.
- [x] `docker`: construye la imagen.
- [x] `docker`: login y push condicionados a tags `v*`.
- [x] `deploy`: dispara webhook de OnRender en `main`.
- [x] Run `46934241981` en `success` para `quality` y `docker`.
- [x] Existe tag `v*`, por lo que el push a DockerHub puede ejecutarse.
- [x] Secretos de DockerHub cargados; el push automático queda habilitado al re-ejecutar el run.
- [ ] Secreto `RENDER_DEPLOY_HOOK` pendiente de configurar.
- [~] El job `deploy` solo corre en `main` y depende del webhook de Render.
- [x] Badges de CI, release y DockerHub añadidos al README.
- [x] La imagen fue probada localmente con `docker compose` y `GET /health`.
- [ ] Falta smoke test automático post-despliegue.

---

## 11. Despliegue e IaC

- [x] `render.yaml` con runtime `image`, healthcheck `/health` y variables.
- [x] Blueprint simplificado: se retiraron `MLFLOW_*` (no las usa la API en runtime), quedando solo `PYTHONUNBUFFERED` y `DRIFT_Z_THRESHOLD` para un despliegue de un clic.
- [x] `docker-compose.yml` como IaC local.
- [x] `Dockerfile` con soporte de `$PORT` para OnRender.
- [x] Imagen pública disponible para que Render la consuma.
- [x] Servicio desplegado en OnRender: https://paysim-fraud-api-wzgo.onrender.com
- [x] Evidencia de despliegue: `/health` 200, `/docs` 200 y `/model/info` con métricas del modelo.
- [~] El stack de monitoreo (Prometheus/Grafana/Evidently) corre en local vía `docker compose`; no se desplegó en la nube.
- [~] URL de Render (`*.onrender.com`) documentada; sin dominio propio ni DNS.
- [ ] No hay backups ni persistencia de artefactos en la nube.

> El `Context.md` pide "links de despliegue en OnRender u otro servicio" para el correo/WhatsApp; la URL ya está disponible y documentada en el README.

---

## 12. Monitoreo y observabilidad

- [x] Prometheus configurado con scrape cada 5 s (`monitoring/prometheus/prometheus.yml`).
- [x] Dashboard Grafana provisionado (`Dashboards > Metrics`, refresh 5 s).
- [x] Gauges de `prediction_requests_total`, `prediction_drift_total` y `process_cpu_seconds_total`.
- [x] Datasource de Grafana provisionado.
- [x] Reportes Evidently por periodo (`401-500`, `501-600`, `601-743`).
- [x] Servidor web Evidently con selector de proyecto y periodo.
- [x] Reportes agregados en `reports/evidently_data_drift.html` y `reports/data_drift_report.html`.
- [x] Detección de drift por petición con z-score (`DRIFT_Z_THRESHOLD`).
- [x] Monitoreo de performance por ventanas de 24 steps.
- [x] Evidencias visuales en `monitoring/evidence/`: `grafana-metrics.png`, `prometheus-query.png`, `evidently-data-drift.png`, `mlflow-run.png`.
- [x] El servidor Evidently expone `/metrics`; Prometheus lo marca `up`.
- [ ] No hay reglas de alerta en Prometheus ni Alertmanager.
- [ ] No hay retención de métricas a largo plazo documentada.
- [x] Tráfico real de `send_traffic.py` reflejado en Grafana y Prometheus (61 peticiones, 11 con drift).
- [ ] No hay integración de Evidently en tiempo real (solo reportes pregereados).

**Cómo generar evidencias:**

```powershell
docker compose up --build -d
.\.venv\Scripts\python.exe monitoring/send_traffic.py --rows 60
# Abrir http://localhost:3000, http://localhost:9090 y http://localhost:8080
# Guardar capturas en reports/ o docs/
```

---

## 13. Pruebas y calidad

- [x] 16 tests automatizados.
- [x] Cobertura de API, datos, features, pipeline, entrenamiento, scoring y drift.
- [x] `ruff` sin errores.
- [x] `pytest` completo pasa en 131,75 s.
- [ ] No hay reporte de cobertura (`pytest-cov`).
- [ ] No hay `pre-commit`.
- [ ] No hay escaneo de seguridad de dependencias.
- [ ] No hay smoke test contra el contenedor o el despliegue.

---

## 14. Documentación y evidencias

- [x] `README.md` con secciones a-e.
- [x] `MODEL_CARD.md`.
- [x] `CHANGELOG.md`.
- [x] `monitoring/README.md`.
- [x] `CHECKLIST.md` (este documento).
- [x] Reportes HTML/JSON de Evidently y drift.
- [x] Figuras de evaluación.
- [~] README con botón de despliegue a Render; falta la URL final del servicio.
- [x] README con URL de DockerHub.
- [x] README con enlaces MLflow del Proyecto 4.
- [x] Capturas de pantalla de las herramientas en `monitoring/evidence/`.
- [ ] No hay diagrama de arquitectura visual fuera del Mermaid.
- [ ] No hay licencia si se requiere publicación abierta.

---

## 15. Acciones priorizadas para cerrar la entrega

1. [x] Corregir el tracking de MLflow: usar `Proyecto-4` y actualizar `.env`, README y CHANGELOG.
2. [x] Crear y publicar el tag/release `v1.0.0` en GitHub.
3. [x] Construir las imágenes Docker y levantar el stack completo con `docker compose`.
4. [x] Publicar la imagen en DockerHub con tag `1.0.0`.
5. [x] Configurar secretos `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` en GitHub; falta `RENDER_DEPLOY_HOOK`.
6. [x] Corregir la condición de push en el workflow de GitHub Actions.
7. [x] Desplegar la API en OnRender y añadir la URL al README (https://paysim-fraud-api-wzgo.onrender.com).
8. [x] Generar y guardar las 4 capturas de evidencia (Grafana, Prometheus, Evidently, MLflow).
9. [x] Corregir el scrape de Prometheus hacia `evidently:8080/metrics`.
10. [x] Copiar el dataset PaySim a `data/raw` y corregir `.env`.
11. [ ] (Opcional) Implementar Data Lake con S3/MinIO o DVC remoto.
12. [ ] (Opcional) Añadir notebook de exploración y reporte de cobertura.

---

## 16. Veredicto

El proyecto está **implementado, probado, versionado, publicado en DockerHub, desplegado en OnRender y con evidencias de monitoreo**. Todos los requisitos obligatorios de `Context.md` quedan cubiertos. Data Lake y notebooks quedan como mejoras opcionales.

---

## 17. Enlaces de publicación y verificación

| Recurso | URL |
| --- | --- |
| Repositorio GitHub | https://github.com/0DaikiHajime0/Proyecto-4 |
| Pull Request de cierre | https://github.com/0DaikiHajime0/Proyecto-4/pull/1 |
| Release `v1.0.0` | https://github.com/0DaikiHajime0/Proyecto-4/releases/tag/v1.0.0 |
| CI/CD `main` | https://github.com/0DaikiHajime0/Proyecto-4/actions/runs/46934982583 |
| DockerHub API | https://hub.docker.com/r/daikihajime/paysim-fraud-api |
| DockerHub Evidently | https://hub.docker.com/r/daikihajime/paysim-evidently |
| MLflow/DagsHub Proyecto 4 | https://dagshub.com/0DaikiHajime0/Proyecto-4.mlflow/#/experiments/0/runs/fb5c9ac73f0341e4a5fa7d43d9708072 |
| API local | http://localhost:8000/docs |
| Grafana local | http://localhost:3000 (`admin`/`admin`) |
| Prometheus local | http://localhost:9090 |
| Evidently local | http://localhost:8080 |
| OnRender (API en vivo) | https://paysim-fraud-api-wzgo.onrender.com/docs |
