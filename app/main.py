"""Punto de entrada FastAPI: API REST + interfaz web estática."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import inspect, text

from app import models  # noqa: F401  (registra las tablas)
from app.config import FRONTEND_DIR
from app.database import Base, engine
from app.routers import api

DESCRIPTION = """
Servicio de IA que **clasifica el sistema del vehículo afectado** (ABS, refrigeración, combustible, …)
a partir de los síntomas y de los resultados de dos pasos de diagnóstico.

Metodología: **CRISP-ML(Q)**. Modelo: TF-IDF + Regresión Logística, evaluado con partición
agrupada por componente (sin fuga de información).
"""


def _migrate_existing_tables() -> None:
    """Agrega columnas nuevas si la base de datos ya existía de una versión previa."""
    migrations = {
        "predictions": {
            "actual_category": "VARCHAR(100)",
        },
        "training_files": {
            "total_rows": "INTEGER NOT NULL DEFAULT 0",
            "duplicate_rows": "INTEGER NOT NULL DEFAULT 0",
            "invalid_rows": "INTEGER NOT NULL DEFAULT 0",
        },
    }
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, cols in migrations.items():
            if not insp.has_table(table):
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for col_name, col_def in cols.items():
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)  # BD inicialmente vacía: el 1er entrenamiento se realiza cargando CSV desde la UI
    _migrate_existing_tables()
    yield


app = FastAPI(
    title="API de Diagnóstico Automotriz con IA", version="1.0.0", description=DESCRIPTION, lifespan=lifespan,
    openapi_tags=[
        {"name": "Predicción", "description": "Clasificar y consultar el historial."},
        {"name": "Modelo", "description": "Métricas, versiones y reentrenamiento."},
        {"name": "Entrenamiento", "description": "Archivos de entrenamiento."},
        {"name": "Sistema", "description": "Salud del servicio."},
    ],
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(api.router)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/health", tags=["Sistema"], summary="Estado del servicio")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")
