# Model Card — PaySim Fraud Classifier

## Resumen

| Campo | Valor |
| --- | --- |
| Tipo de problema | Clasificación binaria supervisada de transacciones |
| Modelo seleccionado | Random Forest (`class_weight=balanced_subsample`) |
| Selección | AutoML Optuna; PR-AUC temporal de validación (12 trials) |
| Umbral reportado | 0,617312 (F1 maximizado en `step 301..400`) |
| Artefacto | `app/best_model.pkl` + `app/metadata.json` |
| Datos | PaySim, 6.362.620 filas, 11 columnas, `step` 1–743 |
| Estado | Evaluación temporal reproducida; run y modelo registrados en MLflow/DagsHub |
| Revisión de datos | MD5 DVC `e92a5f7447f43712f1dca473d0b0fa85` |
| Entorno de ejecución | Python 3.11.9, scikit-learn 1.5.2, Optuna 3.6.1 |
| Run MLflow | `fb5c9ac73f0341e4a5fa7d43d9708072` (registro `paysim-fraud-detector`, v1) |

## Uso previsto

Priorizar transacciones para análisis de fraude en un escenario académico y simulado. No usar como decisión autónoma ni interpretar el umbral como política real sin costos de revisión, fraude perdido y experiencia de clientes.

## Datos y evaluación

Referencia `step <= 400`; entrenamiento `step <= 300`; selección de hiperparámetros y umbral `step 301..400`; holdout temporal final `step >= 401`. La búsqueda AutoML usa hasta 200.000 filas de entrenamiento y 75.000 de validación por trial, y garantiza una evaluación de cada algoritmo. El modelo final se ajusta con hasta 250.000 filas de referencia. La partición de evaluación no se usa para seleccionar el modelo.

| Periodo | PR-AUC | ROC-AUC | Precisión | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validación temporal (301–400) | 0,999857 | 0,99999991 | 0,998143 | 0,999071 | 0,998607 |
| Holdout temporal etiquetado (401–743) | 0,999997 | 0,99999998 | 1,000000 | 0,875268 | 0,933486 |

El holdout contiene 575.590 filas: 3.270 verdaderos positivos, 466 falsos negativos y cero falsos positivos al umbral 0,617312. El desempeño casi perfecto es propio de los patrones simulados de PaySim y requiere investigación de disponibilidad de features; no es evidencia de igual rendimiento en transacciones reales.

## Explicabilidad

La importancia nativa del Random Forest sobre 1.000 filas de referencia asigna 36,0 % a `errorBalanceOrig`, 13,0 % a `newbalanceOrig`, 11,4 % a `oldbalanceOrg`, 6,2 % a `amount`, 5,3 % a `isMerchantDest` y 3,9 % a `type=TRANSFER`. Son explicaciones del modelo, no causas del fraude. La salida completa está en `reports/global_feature_importance.csv`.

## Limitaciones y riesgos

- PaySim simula transferencias y reglas de fraude; la distribución difiere de operación real.
- `newbalanceOrig`/`newbalanceDest` son saldos posteriores. Si no están disponibles al momento de inferencia, existe fuga temporal/operativa y este pipeline no es válido para esa interfaz.
- La tasa de fraude es 0,1291 %; pequeñas variaciones de prevalencia pueden alterar la precisión y la carga de alertas. En producción simulada la prevalencia subió a 0,625 %.
- La última ventana contiene pocas observaciones y solo positivos; sus métricas tienen bajo soporte y ROC-AUC no se define.
- No se dispone de costos de negocio ni de labels online retrasados; no hay validación en producción real.
- La ficha Kaggle indica licencia “Unknown”; mantener atribución y confirmar permiso antes de publicar una copia del dataset.

## Monitoreo

La API expone `prediction_requests_total`, `prediction_drift_total`, `prediction_fraud_total`, `prediction_latency_seconds` y las métricas de proceso. Prometheus las recolecta cada 5 s y Grafana las visualiza en gauges. El drift por petición se calcula con z-score sobre `app/reference_stats.json`; Evidently genera reportes de Data Drift por periodo (`401-500`, `501-600`, `601-743`). Los cambios son alertas para investigar, no una demostración causal de concept drift.
