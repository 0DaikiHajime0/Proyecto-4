# Contexto Completo: Proyecto Final - Curso IV (Machine Learning Engineering)

## 1. Objetivo General
Enfrentar al estudiante a casos reales donde priman la experiencia y el liderazgo técnico, enfocándose en la implementación técnica de soluciones que resuelven problemas de gran escala y evaluando específicamente el conocimiento en **despliegue de modelos de Machine Learning**.

---

## 2. Fechas, Plazos y Medios de Entrega
* **Duración:** Dos semanas para realizar la prueba.
* **Fecha máxima de entrega:** Sábado 12 de diciembre de 2026 (se evaluará el último commit realizado hasta esta fecha).
* **Canales de envío:**
  1. **Classroom del curso:** Se habilitará una tarea donde se debe colocar el enlace del repositorio de GitHub. *(Nota: El enlace se puede compartir desde su creación, pero para la fecha de entrega final no debe haber commits adicionales).*
  2. **Correo electrónico del docente:** `jucebuendian.22@gmail.com` y/o WhatsApp del docente (compartiendo el repositorio de GitHub y los links de despliegue en OnRender u otro servicio).

---

## 3. Entregable Principal y Versionamiento
* **Repositorio de GitHub:** Debe entregarse en **versión `1.0.0`** (tag/release).
  * *Nota importante:* En caso de reutilizar el mismo proyecto y repositorio del Curso 1 de la especialización, se debe crear una **versión `3.0.0`** en GitHub.

---

## 4. Estructura y Requisitos del Repositorio

### 4.1. Archivo `README.md`
Debe contener de forma estructurada las siguientes secciones:
* **a. Problema de ML y diagrama de flujo del proyecto:** Definición del problema (Supervisado - Clasificación) y representación visual del flujo.
* **b. Diccionario de features:** Documentación clara de las variables para realizar consultas al endpoint `/predict` en FastAPI.
* **c. Flujo End-to-End, Arquitectura y Best Model:** Definición de la arquitectura completa del sistema y justificación del mejor modelo de ML seleccionado para producción.
* **d. Stack Tecnológico y Estrategia MLOps/DevOps:** Definición de herramientas estándar que permitan a los científicos de datos desarrollar y desplegar modelos rápidamente en producción, cubriendo:
  * **Control de versiones de código:** Git / GitHub.
  * **Gestión del artefacto del modelo:** En la carpeta `/app` se debe colocar el archivo `.pkl` del mejor modelo y continuar con los pasos de despliegue.
  * **Infraestructura como Código (IaC) y Despliegue:** Herramientas utilizadas para provisionar y desplegar el sistema.
  * **Librerías, Frameworks y Servicios Cloud:** FastAPI, Docker, DockerHub, OnRender, etc.
  * **Solución CI/CD:** GitHub Actions, Webhooks, Jenkins y/o Azure DevOps.
  * **Monitoreo y Observabilidad:** Métricas de performance del modelo, métricas de aplicación y herramientas de visualización (Prometheus, Grafana, Evidently AI).
* **e. Conclusiones:** Hallazgos principales del proyecto y del proceso de despliegue.

### 4.2. Carpeta de Monitoreo y Evidencias Visuales
Se requiere implementar y evidenciar el monitoreo del sistema y de los datos. El documento establece los siguientes ejemplos visuales como referencia esperada:

1. **Grafana (Dashboards de Métricas):**
   * *Descripción de la imagen de referencia:* Panel de Grafana ("Dashboards > Metrics") con visualización tipo *Gauge* (velocímetros) en tiempo real (Refresh 5s) mostrando métricas clave:
     * `prediction_drift_total` (ej. valor `53`)
     * `prediction_requests_total` (ej. valor `59`)
     * `process_cpu_seconds_total` (ej. valor `12.4`)
     * Todas apuntando a `instance="host.docker.internal:8000", job="fastapi"`.
2. **Prometheus (Recolección de Métricas):**
   * *Descripción de la imagen de referencia:* Interfaz de consultas (Query) de Prometheus ejecutando y mostrando series temporales/tablas para:
     * `prediction_requests_total{instance="host.docker.internal:8000", job="fastapi"}` -> `59`
     * `prediction_drift_total{instance="host.docker.internal:8000", job="fastapi"}` -> `53`
3. **Evidently AI (Reportes de Data Drift):**
   * *Descripción de la imagen de referencia:* Dashboard web de Evidently AI mostrando el reporte *"Report: Data drifts"* con selector de proyecto y selector de periodos de tiempo.
   * Muestra alertas de detección de drift (ej. *"Drift is detected for 77.78% of features (14 out of 18). Dataset Drift is detected"*).
   * Tabla comparativa por feature (`unit_sales`, `prediction`, etc.) indicando tipo (`num`), histogramas de *Reference Distribution* vs *Current Distribution*, estado de *Data Drift*, test estadístico aplicado (*Wasserstein distance (normed)*) y *Drift Score*.

### 4.3. Evidencia de Experimentación (MLflow)
* Se debe incluir el enlace con evidencia de los experimentos realizados en **MLflow** con sus respectivos artefactos y el registro del modelo productivo.
* **Link de referencia dado en la guía:** [Ejemplo de Experimentos en DagsHub / MLflow](https://dagshub.com/abdala9512/fake-news-poc/experiments)

---

## 5. Indicaciones Técnicas y Dataset

* **Tipo de Problema:** Aprendizaje Supervisado — **Clasificación** (Detección de fraude financiero).
* **Dataset:** `PS_20174392719_1491204439457_log.csv` (Simulación de transacciones financieras PaySim).
* **Estrategia de Partición Temporal (Train/Reference vs. Production):**
  * **Datos de Referencia / Entrenamiento:** Desde el `step 1` hasta el `step 400`.
  * **Datos de Producción (Inferencia / Monitoreo de Drift):** Desde el `step 401` hasta el último `step` (`744`).

---

## 6. Anexo 1: Diccionario de Datos y Feature Engineering

### 6.1. Diccionario de Datos Original
| Variable | Tipo / Formato | Descripción |
| :--- | :--- | :--- |
| **`step`** | Numérica (Entero) | Unidad de tiempo en el mundo real. `1 step = 1 hora`. Total de pasos: `744` (simulación de 30 días). |
| **`type`** | Categórica | Tipo de transacción: `CASH-IN` (depósito), `CASH-OUT` (retiro), `DEBIT` (débito), `PAYMENT` (pago) y `TRANSFER` (transferencia). |
| **`amount`** | Numérica (Float) | Importe de la transacción en moneda local. |
| **`nameOrig`** | Texto / ID | Cliente que inició la transacción. |
| **`oldbalanceOrg`** | Numérica (Float) | Saldo inicial de la cuenta de origen antes de la transacción. |
| **`newbalanceOrig`** | Numérica (Float) | Nuevo saldo de la cuenta de origen después de la transacción. |
| **`nameDest`** | Texto / ID | Cliente destinatario de la transacción. |
| **`oldbalanceDest`** | Numérica (Float) | Saldo inicial del destinatario antes de la transacción. *(Nota: No hay información para clientes cuyos nombres comienzan con `M` - Merchants/Comerciantes)*. |
| **`newbalanceDest`** | Numérica (Float) | Nuevo saldo del destinatario después de la transacción. *(Nota: No hay información para clientes cuyos nombres comienzan con `M` - Merchants/Comerciantes)*. |
| **`isFraud`** | Binaria (Target) | Indica transacciones realizadas por agentes fraudulentos (toma de control de cuentas para vaciar fondos mediante transferencias y retiros). **Variable Objetivo**. |
| **`isFlaggedFraud`** | Binaria | Marca intentos ilegales según reglas de negocio (intentar transferir más de `200,000` en una sola transacción). |

### 6.2. Variables Disponibles y Sugerencias de Feature Engineering
* **Variables directas:** `step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `isFraud` (target).
* **Variables categóricas:** `type`, `nameOrig`, `nameDest` *(los IDs exactos no aportan por sí solos, pero permiten extraer patrones como Clientes vs. Merchants)*.
* **Variables derivadas sugeridas (Feature Engineering):**
  1. **Consistencia en origen:** Diferencia entre `oldbalanceOrg` y `newbalanceOrig` ($\text{oldbalanceOrg} - \text{newbalanceOrig}$).
  2. **Consistencia en destino:** Diferencia entre `oldbalanceDest` y `newbalanceDest` ($\text{newbalanceDest} - \text{oldbalanceDest}$).
  3. **Ratio de vaciado:** $\frac{\text{amount}}{\text{oldbalanceOrg}}$ (porcentaje del saldo disponible que se intenta transferir).
  4. **Indicador de Merchant:** Variable binaria indicando si `nameDest` empieza con `"M"`.
  5. **Variables Dummy:** Codificación de los tipos de transacción relevantes (`CASH-OUT`, `TRANSFER`).

### 6.3. Patrones de Potencial Predictivo
* En transacciones fraudulentas es común observar inconsistencias contables donde `newbalanceOrig` no cuadra matemáticamente con `amount`.
* Transferencias de montos elevados hacia cuentas vacías o comerciantes (*merchants*).
* Vaciado completo de la cuenta de origen ($\text{amount} = \text{oldbalanceOrg}$).

---

## 7. Buenas Prácticas y Enlaces de Referencia Sugeridos
* **Estructura del `README.md`:** Seguir estándares de sintaxis Markdown -> [Guía básica de Markdown](https://markdown.es/)
* **Control de archivos ignorados (`.gitignore`):** Agregar excepciones para datasets pesados, entornos virtuales y archivos temporales -> [Documentación GitHub: Ignoring files](https://docs.github.com/es/get-started/git-basics/ignoring-files)
* **Carpetas provisionales:** Utilizar archivos `.gitkeep` para mantener en el repositorio carpetas vacías necesarias en la estructura (ej. `data/`, `tmp/`).
* **Flujo de trabajo en Git:** Documentar los Pull Requests acorde a los cambios realizados y fusionarlos hacia la rama `main` siguiendo el estándar GitHub Flow -> [Documentación GitHub Flow](https://docs.github.com/es/get-started/using-github/github-flow)
```

Con este documento ya tenemos toda la hoja de ruta y los requerimientos exactos del proyecto. ¿Por qué parte quieres que empecemos a construir el repositorio (por ejemplo, el pipeline de entrenamiento/MLflow con el dataset PaySim, la API en FastAPI o la arquitectura de contenedores y monitoreo)?