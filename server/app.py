import base64
import math

from flask import Flask, jsonify, request
from flask_cors import CORS

from config.config import CORS_ORIGINS, HOST, PORT
from lib.smplx import get_smplx_mesh, load_smplx_model
from lib.utils import BetaPredictor

app = Flask(__name__)
CORS(app, origins=CORS_ORIGINS)

predictor = BetaPredictor()
for _gender in predictor.genders:
    load_smplx_model(_gender)


@app.get("/api/meta")
def meta():
    return jsonify({
        "genders": predictor.genders,
        "features": [{"key": f.key, "column": f.column, "mean": f.mean, "std": f.std} for f in predictor.features],
    })


@app.post("/api/convert-measurements")
def convert_measurements():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "expected a JSON object"}), 400

    gender = data.get("gender")
    if gender not in predictor.genders:
        return jsonify({"error": f"gender must be one of {predictor.genders}"}), 400

    measurements: dict[str, float] = {}
    invalid = []
    for f in predictor.features:
        value = data.get(f.key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
            measurements[f.key] = float(value)
        else:
            invalid.append(f.key)
    if invalid:
        return jsonify({"error": "missing or non-positive measurements", "fields": invalid}), 400

    betas = predictor.predict(measurements, gender)
    return jsonify({
        "predicted_betas": betas[0].tolist(),
        "mesh": base64.b64encode(get_smplx_mesh(betas, gender)).decode("ascii"),
    })


if __name__ == "__main__":
    app.run(host=HOST, port=PORT)
