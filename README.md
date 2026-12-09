# Diagnóstico Automotriz con IA

Servicio de IA (FastAPI) + cliente web que **clasifica el sistema del vehículo afectado**
(ABS, Cooling, Fuel, Electrical, …) a partir de los síntomas y de los resultados de dos pasos de diagnóstico.
Metodología **CRISP-ML(Q)** (cronograma en `docs/Cronograma_CRISP-ML-Q.xlsx`).

- **Tipo de problema:** clasificación supervisada multiclase (11 clases).
- **Modelo:** TF-IDF + Regresión Logística (`class_weight=balanced`), hiperparámetros por GridSearch (F1 macro).
- **Evaluación:** partición agrupada por componente (`StratifiedGroupKFold`) → se mide sobre componentes **no vistos**.

## Ejecutar
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```
- Interfaz web: http://localhost:8000
- Swagger UI: http://localhost:8000/docs  ·  Documento exportado: `docs/openapi.json`

En una **instalación limpia** (sin directorio `storage/` previo ni volumen Docker existente), el sistema inicia con la **base de datos vacía** (sin archivos locales ni modelo previo); en reinicios posteriores se conservan los datos ya persistidos.
Para el primer entrenamiento, carga un archivo `.csv` desde la interfaz web (pestaña **Entrenamiento**) o mediante `POST /api/v1/training-files` y ejecuta `POST /api/v1/retrain`.
Con Docker: `docker build -t ia-auto . && docker run -p 8000:8000 -v ia-data:/data ia-auto`.

## Endpoints (`/api/v1`)
| Requisito | Método y ruta |
|---|---|
| Enviar datos y obtener predicción | `POST /predict` |
| Registrar resultado real de predicción | `PATCH /predictions/{prediction_id}` |
| Historial de predicciones | `GET /predictions` |
| Métricas del modelo | `GET /metrics` |
| Entrenar / Reentrenar desde la BD | `POST /retrain` |
| Cargar CSV a BD y consultar cargas | `POST /training-files`, `GET /training-files`, `GET /training-stats` |
| Extra: versiones / rollback / ejemplos | `GET /models`, `POST /models/{id}/activate`, `GET /examples` |

Formato del archivo de entrenamiento: únicamente `.csv` con columnas `category, symptoms, step_1, result_1, step_2, result_2`
(opcionales: `subcategory`, `component_id`). Todas las filas válidas y no duplicadas se almacenan directamente en la base de datos.
Datasets de prueba incluidos: `data/prueba_1_inicial.csv` y `data/prueba_2_incremental.csv` (o `data/automotive_faults_tabular.csv`).

## Estructura
```
app/            API (main, routers, services, models, schemas) y ML (app/ml)
frontend/       Cliente web (HTML/CSS/JS sin dependencias)
db/             schema.sql y diagrama ER (er_diagram.md / .png)
docs/           openapi.json, cronograma, matriz de confusión
notebooks/      Experimentación (fases 1-4 de CRISP-ML(Q))
tests/          pytest (API, BD, validaciones)
```

## Resultados (componentes no vistos)
| Métrica | Hold-out | CV agrupada anidada (4 folds) |
|---|---|---|
| Accuracy | 0.493 | 0.543 ± 0.080 |
| F1 macro | 0.489 | 0.457 ± 0.085 |
| Balanced accuracy | 0.501 | 0.489 ± 0.075 |

Referencia: azar ≈ 0.09 y clase mayoritaria = 0.159 de accuracy. Las clases con pocos componentes
(Steering, Wheels & Tires) se excluyen por no poder separarse por grupo.
