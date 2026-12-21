import json
from pathlib import Path

import requests

examples_file = Path(__file__).with_name("examples.json")
examples = json.loads(examples_file.read_text(encoding="utf-8"))

for model in ("logistic", "svm", "tree", "knn"):
    url = f"http://127.0.0.1:8000/predict/{model}"

    for number, example in enumerate(examples, start=1):
        penguin = {key: value for key, value in example.items() if key != "species"}
        response = requests.post(url, json=penguin, timeout=10)
        response.raise_for_status()
        result = response.json()

        comment = "Acierto" if result["species"] == example["species"] else "Error"
        print(f"\nPetición {number} · POST {url}")
        print(f"Datos: {penguin}")
        print(f"Respuesta: {result}")
        print(f"Comentario: {comment}. Especie real: {example['species']}.")