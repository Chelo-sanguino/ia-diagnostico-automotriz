import io
import sqlite3

from app.config import BASE_DIR, UPLOAD_DIR

SAMPLE = {
    "symptoms": "ABS warning light on",
    "step_1": "Check ABS fuse", "result_1": "Blown",
    "step_2": "Inspect wiring to ABS module", "result_2": "Good wiring",
}


def _ensure_seeded(client):
    """Permite ejecutar pruebas que requieren datos/modelo de forma independiente."""
    stats = client.get("/api/v1/training-stats").json()
    if stats["total_records"] == 0:
        csv_bytes = (BASE_DIR / "data" / "automotive_faults_tabular.csv").read_bytes()
        up = client.post(
            "/api/v1/training-files",
            files={"file": ("automotive_faults_tabular.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert up.status_code == 201
    if not stats["has_active_model"]:
        rt = client.post("/api/v1/retrain", json={"activate": True})
        assert rt.status_code == 200


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_starts_empty_without_initial_model(client):
    stats = client.get("/api/v1/training-stats").json()
    assert stats["total_records"] == 0
    assert stats["has_active_model"] is False
    assert client.get("/api/v1/metrics").status_code == 503
    assert client.post("/api/v1/predict", json=SAMPLE).status_code == 503
    assert client.post("/api/v1/retrain", json={"activate": True}).status_code == 422
    assert client.get("/api/v1/examples?n=3").json() == []


def test_upload_rejects_bad_files(client):
    r = client.post("/api/v1/training-files", files={"file": ("x.txt", b"hola", "text/plain")})
    assert r.status_code == 422
    r = client.post("/api/v1/training-files", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422 and "Faltan columnas" in r.json()["detail"]


def test_first_csv_upload_and_initial_training(client):
    csv_bytes = (BASE_DIR / "data" / "automotive_faults_tabular.csv").read_bytes()
    up = client.post(
        "/api/v1/training-files",
        files={"file": ("automotive_faults_tabular.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    body = up.json()
    assert body["previous_in_db"] == 0
    assert body["inserted_rows"] > 0
    assert body["total_in_db"] == body["inserted_rows"]
    assert body["total_rows"] == body["inserted_rows"] + body["duplicate_rows"] + body["invalid_rows"]
    assert "Se enviaron" in body["message"]
    # No se deben almacenar archivos en disco
    assert list(UPLOAD_DIR.iterdir()) == []

    rt = client.post("/api/v1/retrain", json={"activate": True})
    assert rt.status_code == 200, rt.text
    new = rt.json()["new_model"]
    assert new["source"] == "initial"
    assert new["is_active"] is True


def test_incremental_csv_validation_duplicates_and_retrain(client):
    _ensure_seeded(client)
    before_stats = client.get("/api/v1/training-stats").json()
    initial_total = before_stats["total_records"]

    # 2 nuevas válidas + 1 duplicada (de SAMPLE / dataset) + 2 inválidas (sin category / fila malformada)
    csv_data = (
        b"category,subcategory,symptoms,step_1,result_1,step_2,result_2\n"
        b"ABS System,Nuevo sensor,ABS light flickers intermittently,Check sensor,Loose,Check wiring,Good\n"
        b"ABS System,Nuevo sensor,ABS light flickers intermittently,Check sensor,Tight,Check wiring,Faulty\n"
        b"ABS System,Nuevo sensor,ABS light flickers intermittently,Check sensor,Loose,Check wiring,Good\n"
        b",Missing cat,Engine stalls at idle,Check fuel,Low,Check spark,Good\n"
        b"ABS System,Bad row\n"
    )
    up = client.post("/api/v1/training-files", files={"file": ("inc.csv", io.BytesIO(csv_data), "text/csv")})
    assert up.status_code == 201, up.text
    res = up.json()
    assert res["total_rows"] == 5
    assert res["inserted_rows"] == 2
    assert res["duplicate_rows"] == 1
    assert res["invalid_rows"] == 2
    assert res["previous_in_db"] == initial_total
    assert res["total_in_db"] == initial_total + 2
    assert "Se enviaron 5 filas para carga:" in res["message"]
    assert "Se cargaron 2 filas exitosamente" in res["message"]
    assert "1 filas no fueron cargadas por duplicidad" in res["message"]
    assert "2 eran inv" in res["message"]

    before_models = client.get("/api/v1/models").json()
    rt = client.post("/api/v1/retrain", json={"activate": True})
    assert rt.status_code == 200, rt.text
    new = rt.json()["new_model"]
    assert new["source"] == "retrain"
    assert new["is_active"] is True
    assert len(client.get("/api/v1/models").json()) == len(before_models) + 1

    # rollback a la versión anterior
    old_id = rt.json()["previous_active_model"]["id"]
    assert client.post(f"/api/v1/models/{old_id}/activate").json()["is_active"]
    assert client.get("/api/v1/metrics").json()["model_version"] == old_id
    assert client.post("/api/v1/models/99999/activate").status_code == 404


def test_predict_actual_result_and_history(client):
    _ensure_seeded(client)
    new_case = {
        "symptoms": "Loud metallic grinding noise from front wheel when braking",
        "step_1": "Inspect brake pads and ABS ring", "result_1": "Worn pads and cracked tone ring",
        "step_2": "Scan wheel speed sensor", "result_2": "Erratic signal",
    }
    r = client.post("/api/v1/predict", json=new_case)
    assert r.status_code == 200
    body = r.json()
    assert body["actual_category"] is None
    assert 0 <= body["confidence"] <= 1 and len(body["top_predictions"]) == 3

    # Rechazar resultado real vacío o solo espacios
    bad_upd = client.patch(f"/api/v1/predictions/{body['id']}", json={"actual_category": "   "})
    assert bad_upd.status_code == 422

    # Registrar resultado real ingresado por el usuario
    upd = client.patch(f"/api/v1/predictions/{body['id']}", json={"actual_category": "ABS System"})
    assert upd.status_code == 200
    assert upd.json()["actual_category"] == "ABS System"

    hist = client.get("/api/v1/predictions?limit=5").json()
    assert hist["total"] >= 1
    assert hist["items"][0]["id"] == body["id"]
    assert hist["items"][0]["predicted_category"] == body["predicted_category"]
    assert hist["items"][0]["actual_category"] == "ABS System"

    # Verificar que la predicción con resultado real alimenta el reentrenamiento
    stats = client.get("/api/v1/training-stats").json()
    assert stats["confirmed_predictions"] >= 1
    max_samples = max(m["training_samples"] for m in client.get("/api/v1/models").json())
    rt = client.post("/api/v1/retrain", json={"activate": True})
    assert rt.status_code == 200
    assert rt.json()["new_model"]["training_samples"] == max_samples + 1


def test_predict_validation(client):
    assert client.post("/api/v1/predict", json={"symptoms": ""}).status_code == 422


def test_metrics(client):
    _ensure_seeded(client)
    m = client.get("/api/v1/metrics").json()
    assert 0 < m["f1_macro"] <= 1 and 0 < m["accuracy"] <= 1
    assert "ABS System" in m["classes"]
    assert len(m["confusion_matrix"]["matrix"]) == len(m["classes"])
    assert m["nested_cv"]["folds"] == 4


def test_examples(client):
    _ensure_seeded(client)
    ex = client.get("/api/v1/examples?n=3").json()
    assert len(ex) == 3 and "symptoms" in ex[0]


def test_schema_sql_matches_orm():
    """db/schema.sql debe crear las mismas tablas que el ORM."""
    sql = (BASE_DIR / "db" / "schema.sql").read_text(encoding="utf-8")
    con = sqlite3.connect(":memory:")
    con.executescript(sql)
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    assert {"model_versions", "predictions", "training_files", "training_records", "model_training_files"} <= tables


def test_openapi_documented(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    for p in [
        "/api/v1/predict", "/api/v1/predictions", "/api/v1/predictions/{prediction_id}",
        "/api/v1/metrics", "/api/v1/retrain", "/api/v1/training-files", "/api/v1/training-stats",
    ]:
        assert p in paths
