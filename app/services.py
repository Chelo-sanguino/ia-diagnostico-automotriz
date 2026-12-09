"""Lógica de negocio: carga en BD, predicción, registro de versiones y entrenamiento."""
from __future__ import annotations

import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import MODEL_DIR
from app.ml.data import DatasetError, build_text, compute_row_hash, parse_csv_rows
from app.ml.training import ALGORITHM, TrainResult, train_model
from app.models import ModelTrainingFile, ModelVersion, Prediction, TrainingFile, TrainingRecord

_lock = threading.RLock()
_cache: dict[int, dict] = {}  # model_version_id -> artefacto cargado en memoria
UPLOAD_ID_OFFSET = 10_000     # component_id de cada carga = upload_id * OFFSET + n


# ---------------------------------------------------------------- versiones --
def get_active_model(db: Session) -> ModelVersion | None:
    return db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))


def register_version(db: Session, result: TrainResult, source: str,
                     files: list[TrainingFile], activate: bool) -> ModelVersion:
    mv = ModelVersion(
        algorithm=ALGORITHM, source=source, artifact_path="",
        accuracy=result.metrics["accuracy"], f1_macro=result.metrics["f1_macro"],
        balanced_accuracy=result.metrics["balanced_accuracy"],
        training_samples=result.metrics["training_samples"], test_samples=result.metrics["test_samples"],
        best_params=result.best_params,
        details={
            "classes": result.classes, "per_class": result.per_class, "confusion_matrix": result.confusion,
            "nested_cv": result.metrics["nested_cv"], "cv_f1_macro": result.metrics["cv_f1_macro"],
            "majority_baseline_accuracy": result.metrics["majority_baseline_accuracy"],
            "n_components": result.n_components,
        },
        is_active=False,
    )
    db.add(mv)
    db.flush()  # obtiene mv.id
    path = MODEL_DIR / f"model_v{mv.id}.joblib"
    joblib.dump({"pipeline": result.pipeline, "classes": result.classes, "version": mv.id}, path)
    mv.artifact_path = str(path)
    for f in files:
        db.add(ModelTrainingFile(model_version_id=mv.id, training_file_id=f.id))
    if activate:
        db.execute(update(ModelVersion).values(is_active=False))
        mv.is_active = True
    db.commit()
    return mv


def activate_version(db: Session, version_id: int) -> ModelVersion:
    with _lock:
        mv = db.get(ModelVersion, version_id)
        if mv is None:
            raise LookupError(f"No existe el modelo {version_id}")
        if not Path(mv.artifact_path).exists():
            raise FileNotFoundError("El artefacto del modelo ya no existe en disco")
        db.execute(update(ModelVersion).values(is_active=False))
        mv.is_active = True
        db.commit()
        return mv


# --------------------------------------------------------------- predicción --
def _load_artifact(mv: ModelVersion) -> dict:
    with _lock:
        if mv.id not in _cache:
            _cache.clear()  # solo mantenemos el modelo en uso
            _cache[mv.id] = joblib.load(mv.artifact_path)
        return _cache[mv.id]


def predict_and_log(db: Session, payload: dict) -> Prediction:
    mv = get_active_model(db)
    if mv is None:
        raise RuntimeError("No hay un modelo activo. Cargue un CSV y entrene el modelo primero.")
    artifact = _load_artifact(mv)
    pipe = artifact["pipeline"]
    text = build_text(payload["symptoms"], payload["step_1"], payload["result_1"],
                      payload["step_2"], payload["result_2"])
    proba = pipe.predict_proba([text])[0]
    order = np.argsort(proba)[::-1][:3]
    classes = pipe.classes_
    top = [{"category": str(classes[i]), "probability": round(float(proba[i]), 4)} for i in order]
    actual = (payload.get("actual_category") or "").strip() or None
    clean_payload = {k: v for k, v in payload.items() if k != "actual_category"}
    row = Prediction(
        model_version_id=mv.id, **clean_payload,
        predicted_category=top[0]["category"], actual_category=actual,
        confidence=top[0]["probability"], top_predictions=top,
    )
    db.add(row)
    db.commit()
    return row


def update_prediction_actual(db: Session, prediction_id: int, actual_category: str) -> Prediction:
    cleaned = actual_category.strip()
    if not cleaned:
        raise ValueError("El resultado real no puede estar vacío.")
    row = db.get(Prediction, prediction_id)
    if row is None:
        raise LookupError(f"No existe la predicción {prediction_id}")
    row.actual_category = cleaned
    db.commit()
    db.refresh(row)
    return row


# ------------------------------------------------------ carga y entrenamiento --
def ingest_csv_to_db(db: Session, original_name: str, content: bytes) -> dict:
    """Valida fila por fila el CSV en memoria y almacena solo filas nuevas en la BD."""
    valid_rows, total_rows, invalid_rows = parse_csv_rows(content)

    with _lock:
        existing_hashes = set(db.scalars(select(TrainingRecord.row_hash)))
        previous_in_db = len(existing_hashes)

        new_rows: list[dict] = []
        duplicate_rows = 0
        for r in valid_rows:
            if r["row_hash"] in existing_hashes:
                duplicate_rows += 1
            else:
                existing_hashes.add(r["row_hash"])
                new_rows.append(r)

        upload_rec = TrainingFile(
            original_name=original_name,
            stored_path="",
            file_format="csv",
            rows_count=len(new_rows),
            total_rows=total_rows,
            duplicate_rows=duplicate_rows,
            invalid_rows=invalid_rows,
            categories_count=len({r["category"] for r in new_rows}),
        )
        db.add(upload_rec)
        db.flush()

        comp_map: dict[str, int] = {}
        offset = upload_rec.id * UPLOAD_ID_OFFSET
        records: list[TrainingRecord] = []
        for r in new_rows:
            comp_key = r["raw_component_id"] or f"{r['category']}|{r['subcategory'] or r['step_1']}"
            if comp_key not in comp_map:
                comp_map[comp_key] = offset + len(comp_map) + 1
            records.append(TrainingRecord(
                upload_id=upload_rec.id,
                component_id=comp_map[comp_key],
                category=r["category"],
                subcategory=r["subcategory"],
                symptoms=r["symptoms"],
                step_1=r["step_1"],
                result_1=r["result_1"],
                step_2=r["step_2"],
                result_2=r["result_2"],
                row_hash=r["row_hash"],
            ))

        if records:
            db.add_all(records)
        db.commit()
        db.refresh(upload_rec)

        inserted_rows = len(new_rows)
        total_in_db = previous_in_db + inserted_rows
        message = (
            f"Se enviaron {total_rows} filas para carga: "
            f"Se cargaron {inserted_rows} filas exitosamente, "
            f"{duplicate_rows} filas no fueron cargadas por duplicidad y "
            f"{invalid_rows} eran inválidas."
        )
        return {
            "id": upload_rec.id,
            "original_name": upload_rec.original_name,
            "file_format": upload_rec.file_format,
            "rows_count": upload_rec.rows_count,
            "total_rows": upload_rec.total_rows,
            "duplicate_rows": upload_rec.duplicate_rows,
            "invalid_rows": upload_rec.invalid_rows,
            "categories_count": upload_rec.categories_count,
            "uploaded_at": upload_rec.uploaded_at,
            "inserted_rows": inserted_rows,
            "previous_in_db": previous_in_db,
            "total_in_db": total_in_db,
            "message": message,
        }


def get_training_stats(db: Session) -> dict:
    total_records = db.scalar(select(func.count()).select_from(TrainingRecord)) or 0
    confirmed_predictions = (
        db.scalar(
            select(func.count())
            .select_from(Prediction)
            .where(Prediction.actual_category.is_not(None), Prediction.actual_category != "")
        )
        or 0
    )
    categories = list(db.scalars(select(TrainingRecord.category).distinct().order_by(TrainingRecord.category)))
    has_active = get_active_model(db) is not None
    return {
        "total_records": int(total_records),
        "confirmed_predictions": int(confirmed_predictions),
        "categories_count": len(categories),
        "categories": categories,
        "has_active_model": has_active,
    }


def retrain(db: Session, include_uploaded: bool = True, activate: bool = True) -> tuple[ModelVersion, ModelVersion | None, list[TrainingFile]]:
    with _lock:
        previous = get_active_model(db)
        rows = list(db.scalars(select(TrainingRecord).order_by(TrainingRecord.id))) if include_uploaded else []
        confirmed = list(
            db.scalars(
                select(Prediction)
                .where(Prediction.actual_category.is_not(None), Prediction.actual_category != "")
                .order_by(Prediction.id)
            )
        )
        if not rows and not confirmed:
            msg = (
                "No hay registros de entrenamiento en la base de datos. Cargue un archivo CSV primero."
                if include_uploaded
                else "No hay predicciones confirmadas suficientes para entrenar sin los registros cargados."
            )
            raise DatasetError(msg)

        seen_hashes: set[str] = {r.row_hash for r in rows}
        data = [{
            "component_id": r.component_id,
            "category": r.category,
            "subcategory": r.subcategory,
            "symptoms": r.symptoms,
            "step_1": r.step_1,
            "result_1": r.result_1,
            "step_2": r.step_2,
            "result_2": r.result_2,
        } for r in rows]

        fb_comp_map: dict[str, int] = {}
        for p in confirmed:
            actual = (p.actual_category or "").strip()
            if not actual:
                continue
            h = compute_row_hash(actual, p.symptoms, p.step_1, p.result_1, p.step_2, p.result_2)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            comp_key = f"{actual}|{p.step_1}"
            if comp_key not in fb_comp_map:
                fb_comp_map[comp_key] = 1_000_000_000 + len(fb_comp_map) + 1
            data.append({
                "component_id": fb_comp_map[comp_key],
                "category": actual,
                "subcategory": "",
                "symptoms": p.symptoms,
                "step_1": p.step_1,
                "result_1": p.result_1,
                "step_2": p.step_2,
                "result_2": p.result_2,
            })

        df = pd.DataFrame(data)

        has_models = (db.scalar(select(func.count()).select_from(ModelVersion)) or 0) > 0
        source = "retrain" if has_models else "initial"
        files = list(db.scalars(select(TrainingFile).order_by(TrainingFile.id))) if include_uploaded else []
        result = train_model(df)
        mv = register_version(db, result, source=source, files=files, activate=activate)
        return mv, previous, files
