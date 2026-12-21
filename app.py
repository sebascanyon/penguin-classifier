from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from joblib import load

app = Flask(__name__)
model_dir = Path(__file__).parent / "models"
models = {
    name: load(model_dir / f"{name}.joblib")
    for name in ("logistic", "svm", "tree", "knn")
}


@app.post("/predict/<name>")
def predict(name):
    if name not in models:
        return jsonify(error="Modelo desconocido"), 404

    pipeline, labels = models[name]
    penguin = request.get_json(silent=True)

    if not isinstance(penguin, dict) or not set(pipeline.feature_names_in_) <= penguin.keys():
        return jsonify(error="Envía los seis campos del pingüino en JSON"), 400

    try:
        prediction = pipeline.predict(pd.DataFrame([penguin]))
    except (TypeError, ValueError):
        return jsonify(error="Revisa los valores del pingüino"), 400

    species = labels.inverse_transform(prediction)[0]
    return jsonify(model=name, species=str(species))


if __name__ == "__main__":
    app.run(port=8000)