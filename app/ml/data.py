"""Carga, validación y preparación de datos (fases 1 y 2 de CRISP-ML(Q))."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from app.config import MIN_COMPONENTS_PER_CLASS

REQUIRED_COLUMNS = ["category", "symptoms", "step_1", "result_1", "step_2", "result_2"]
TEXT_COLUMNS = REQUIRED_COLUMNS + ["subcategory"]
_NULL_TOKENS = {"", "nan", "null", "none", "na", "n/a"}


class DatasetError(ValueError):
    """El archivo de entrenamiento no cumple el formato esperado."""


def compute_row_hash(
    category: str, symptoms: str, step_1: str, result_1: str, step_2: str, result_2: str
) -> str:
    """Hash determinista para detectar filas duplicadas en la base de datos."""
    payload = json.dumps(
        [category.strip(), symptoms.strip(), step_1.strip(), result_1.strip(), step_2.strip(), result_2.strip()],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_csv_rows(content: bytes) -> tuple[list[dict], int, int]:
    """Lee un CSV en memoria y valida fila por fila.

    Retorna ``(valid_rows, total_rows, invalid_rows)``.
    Cada elemento de ``valid_rows`` contiene los campos normalizados y ``row_hash``.
    """
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"No se pudo decodificar el archivo CSV en UTF-8: {exc}") from exc

    reader = csv.reader(io.StringIO(text))
    try:
        raw_headers = next(reader)
    except StopIteration as exc:
        raise DatasetError("El archivo CSV está vacío.") from exc
    except csv.Error as exc:
        raise DatasetError(f"Error de formato en el CSV: {exc}") from exc

    headers = [h.strip() for h in raw_headers]
    missing = [c for c in REQUIRED_COLUMNS if c not in headers]
    if missing:
        raise DatasetError(
            f"Faltan columnas obligatorias: {', '.join(missing)}. "
            f"Se requieren: {', '.join(REQUIRED_COLUMNS)} (opcionales: component_id, subcategory)."
        )

    valid_rows: list[dict] = []
    total_rows = 0
    invalid_rows = 0

    try:
        for raw_row in reader:
            if not raw_row:
                continue
            total_rows += 1
            if len(raw_row) != len(headers):
                invalid_rows += 1
                continue

            row = dict(zip(headers, raw_row))
            category = (row.get("category") or "").strip()
            symptoms = (row.get("symptoms") or "").strip()
            step_1 = (row.get("step_1") or "").strip()
            result_1 = (row.get("result_1") or "").strip()
            step_2 = (row.get("step_2") or "").strip()
            result_2 = (row.get("result_2") or "").strip()
            subcategory = (row.get("subcategory") or "").strip()
            raw_comp = (row.get("component_id") or "").strip()

            if category.lower() in _NULL_TOKENS or symptoms.lower() in _NULL_TOKENS or len(symptoms) < 3:
                invalid_rows += 1
                continue

            step_1_n = "" if step_1.lower() in _NULL_TOKENS else step_1
            result_1_n = "" if result_1.lower() in _NULL_TOKENS else result_1
            step_2_n = "" if step_2.lower() in _NULL_TOKENS else step_2
            result_2_n = "" if result_2.lower() in _NULL_TOKENS else result_2

            valid_rows.append({
                "category": category,
                "subcategory": "" if subcategory.lower() in _NULL_TOKENS else subcategory,
                "symptoms": symptoms,
                "step_1": step_1_n,
                "result_1": result_1_n,
                "step_2": step_2_n,
                "result_2": result_2_n,
                "raw_component_id": "" if raw_comp.lower() in _NULL_TOKENS else raw_comp,
                "row_hash": compute_row_hash(category, symptoms, step_1_n, result_1_n, step_2_n, result_2_n),
            })
    except csv.Error as exc:
        raise DatasetError(f"Error de formato en el CSV: {exc}") from exc

    if total_rows == 0:
        raise DatasetError("El archivo CSV no contiene filas de datos.")

    return valid_rows, total_rows, invalid_rows


def json_to_dataframe(raw: list[dict]) -> pd.DataFrame:
    """Expande el JSON jerárquico original a una tabla (misma lógica del notebook)."""
    rows = []
    for idx, item in enumerate(raw):
        try:
            cat, subcat = item["category"], item["subcategory"]
            syms = item["symptoms"]
            step1, step2 = item["diagnosis_steps"][0], item["diagnosis_steps"][1]
        except (KeyError, IndexError, TypeError) as exc:
            raise DatasetError(
                f"Registro #{idx + 1} inválido: se esperan 'category', 'subcategory', "
                f"'symptoms' y dos 'diagnosis_steps'."
            ) from exc
        variants = syms + [" + ".join(syms)] if len(syms) > 1 else syms
        for s_var in variants:
            for r1 in step1["result"]:
                for r2 in step2["result"]:
                    is_fault = (r1 == step1["result"][0]) or (r2 == step2["result"][0])
                    rows.append({
                        "component_id": idx + 1,
                        "category": cat,
                        "subcategory": subcat,
                        "symptoms": s_var,
                        "step_1": step1["step"],
                        "result_1": r1,
                        "step_2": step2["step"],
                        "result_2": r2,
                        "diagnostic_status": "Falla Confirmada" if is_fault else "Sin Falla / Normal",
                    })
    return pd.DataFrame(rows)


def load_base_dataset(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as fh:
        return json_to_dataframe(json.load(fh))


def load_training_file(path: Path, id_offset: int = 0) -> pd.DataFrame:
    """Lee un archivo subido por el usuario (.json con el formato original o .csv tabular).

    ``id_offset`` desplaza los ``component_id`` para que no choquen con los del
    dataset base ni con los de otros archivos (evita mezclar grupos distintos).
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            with open(path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if not isinstance(raw, list):
                raise DatasetError("El JSON debe ser una lista de componentes.")
            df = json_to_dataframe(raw)
        elif suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8")
        else:
            raise DatasetError("Formato no soportado: use .csv o .json")
    except (json.JSONDecodeError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DatasetError(f"No se pudo leer el archivo: {exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(
            f"Faltan columnas obligatorias: {', '.join(missing)}. "
            f"Se requieren: {', '.join(REQUIRED_COLUMNS)} (opcionales: component_id, subcategory)."
        )

    df = df.copy()
    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
    df = df.dropna(subset=["category", "symptoms"])
    df = df[(df["category"] != "") & (df["symptoms"] != "")]
    for col in ["step_1", "result_1", "step_2", "result_2"]:
        df[col] = df[col].fillna("")
    if df.empty:
        raise DatasetError("El archivo no contiene filas válidas (category y symptoms son obligatorios).")

    # Agrupación por componente: component_id > subcategory > categoría+paso 1
    if "component_id" in df.columns and df["component_id"].notna().all():
        comp = pd.factorize(df["component_id"].astype(str))[0] + 1
    else:
        key_col = df["subcategory"].fillna("") if "subcategory" in df.columns else df["step_1"]
        comp = pd.factorize(df["category"] + "|" + key_col)[0] + 1
    df["component_id"] = comp + id_offset
    if "subcategory" not in df.columns:
        df["subcategory"] = ""
    return df.reset_index(drop=True)


def build_text(symptoms: str, step_1: str, result_1: str, step_2: str, result_2: str) -> str:
    """Texto único que consume el modelo (misma plantilla que en el entrenamiento)."""
    return f"{symptoms or ''} | {step_1 or ''}: {result_1 or ''} | {step_2 or ''}: {result_2 or ''}"


def build_diagnostic_text(df: pd.DataFrame) -> pd.Series:
    return (
        df["symptoms"].fillna("") + " | " + df["step_1"].fillna("") + ": " + df["result_1"].fillna("")
        + " | " + df["step_2"].fillna("") + ": " + df["result_2"].fillna("")
    )


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina clases con pocos componentes (no se pueden separar por grupo) y duplicados."""
    df = df.copy()
    df["text"] = build_diagnostic_text(df)
    comps = df.groupby("category")["component_id"].nunique()
    valid = comps[comps >= MIN_COMPONENTS_PER_CLASS].index
    df = df[df["category"].isin(valid)]
    df = df.drop_duplicates(subset=["text", "category"])
    return df.reset_index(drop=True)
