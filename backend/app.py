import json, sqlite3, traceback
import numpy as np
import pandas as pd
import joblib
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from config import DATA_PATH, MODEL_DIR, REPORT_DIR, DB_DIR, TARGET
from ml.train import train_all
from ml.pipeline import MODEL_NAMES

app = Flask(__name__)
CORS(app)
DB_DIR.mkdir(exist_ok=True)
DB_PATH = DB_DIR / "predictions.sqlite"

def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, input_json TEXT NOT NULL, results_json TEXT NOT NULL)")
    con.commit()
    return con

def metrics():
    path = REPORT_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None

def ensure_trained():
    if not all((MODEL_DIR / (n.lower().replace(" ", "_") + ".joblib")).exists() for n in MODEL_NAMES):
        train_all()

def load_model(name):
    if name not in MODEL_NAMES:
        raise ValueError("Unknown model selected.")
    ensure_trained()
    return joblib.load(MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib"))

def normalize_input(payload):
    report = metrics()
    if not report:
        ensure_trained()
        report = metrics()
    columns = report["dataset"]["feature_columns"]
    row = {}
    for col in columns:
        value = payload.get(col)
        if value is None or value == "":
            raise ValueError(f"Please provide a value for '{col}'.")
        if col in report["dataset"]["numeric_features"]:
            try: row[col] = float(value)
            except (TypeError, ValueError): raise ValueError(f"'{col}' must be numeric.")
        else:
            row[col] = str(value)
    return pd.DataFrame([row], columns=columns)

def prediction_for(model, frame):
    pred = int(model.predict(frame)[0])
    proba = model.predict_proba(frame)[0]
    return {"prediction":pred, "label":"Default" if pred == 1 else "Non-default",
            "default_probability":round(float(proba[1]),6),
            "non_default_probability":round(float(proba[0]),6)}

@app.get("/api/health")
def health():
    return jsonify({"status":"ok", "trained":metrics() is not None})

@app.get("/api/overview")
def overview():
    m = metrics()
    if not m: return jsonify({"trained":False, "message":"Models have not been trained yet."})
    return jsonify({"trained":True, **m})

@app.get("/api/dataset")
def dataset():
    df = pd.read_csv(DATA_PATH)
    preview = df.head(12).replace({np.nan: None}).to_dict(orient="records")
    missing = {str(k):int(v) for k,v in df.isna().sum().items() if v > 0}
    numeric = df.select_dtypes(include="number")
    describe = numeric.describe().replace({np.nan: None}).to_dict()
    counts = {str(k):int(v) for k,v in df[TARGET].value_counts().sort_index().items()}
    return jsonify({"records":len(df), "columns":len(df.columns), "column_names":df.columns.tolist(),
        "preview":preview, "missing_values":missing, "numeric_summary":describe,
        "class_counts":counts, "default_rate":round(float((df[TARGET] == 1).mean()),4)})

@app.post("/api/train")
def train():
    try:
        report = train_all(force=True)
        return jsonify({"success":True, "message":"All six models trained successfully.", **report})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"success":False, "error":str(e)}),500

@app.get("/api/feature-schema")
def feature_schema():
    ensure_trained()
    return jsonify(json.loads((REPORT_DIR / "feature_schema.json").read_text()))

@app.post("/api/predict/individual")
def predict_individual():
    try:
        body = request.get_json(force=True)
        name = body.get("model")
        frame = normalize_input(body.get("features",{}))
        result = prediction_for(load_model(name),frame)
        result["model"] = name
        return jsonify(result)
    except Exception as e: return jsonify({"error":str(e)}),400

@app.post("/api/predict/combined")
def predict_combined():
    try:
        body = request.get_json(force=True)
        frame = normalize_input(body.get("features",{}))
        results = {name:prediction_for(load_model(name),frame) for name in MODEL_NAMES}
        votes = sum(x["prediction"] for x in results.values())
        probs = [x["default_probability"] for x in results.values()]
        soft_probability = float(np.mean(probs))
        majority_class = 1 if votes > len(MODEL_NAMES)/2 else (0 if votes < len(MODEL_NAMES)/2 else int(soft_probability >= 0.5))
        soft_class = int(soft_probability >= 0.5)
        combined = {
          "majority_voting":{"prediction":majority_class,"label":"Default" if majority_class else "Non-default",
            "default_probability":round(float(votes/len(MODEL_NAMES)),6),"default_votes":int(votes),
            "non_default_votes":int(len(MODEL_NAMES)-votes)},
          "soft_voting":{"prediction":soft_class,"label":"Default" if soft_class else "Non-default",
            "default_probability":round(soft_probability,6),"non_default_probability":round(1-soft_probability,6)},
          "individual_results":results}
        con=db()
        con.execute("INSERT INTO predictions(input_json,results_json) VALUES (?,?)",
                    (json.dumps(body.get("features",{})),json.dumps(combined)))
        con.commit(); con.close()
        return jsonify(combined)
    except Exception as e: return jsonify({"error":str(e)}),400

@app.get("/api/history")
def history():
    con=db()
    rows=con.execute("SELECT id,created_at,input_json,results_json FROM predictions ORDER BY id DESC LIMIT 30").fetchall()
    con.close()
    return jsonify([{"id":r[0],"created_at":r[1],"features":json.loads(r[2]),"results":json.loads(r[3])} for r in rows])

@app.get("/api/research-paper")
def paper():
    return send_from_directory(DATA_PATH.parent,"research_paper.pdf",as_attachment=True)

@app.errorhandler(404)
def not_found(_): return jsonify({"error":"API endpoint not found."}),404

if __name__ == "__main__":
    print("Credit Risk Prediction API: http://127.0.0.1:5000")
    app.run(host="127.0.0.1",port=5000,debug=True)
