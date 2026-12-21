from pathlib import Path

import seaborn as sns
from joblib import dump
from pandas import DataFrame
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = sns.load_dataset("penguins").dropna()
X = df.drop(columns="species")
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convertimos las especies en números y recordamos sus nombres.
labels = LabelEncoder().fit(y_train)
y_train_encoded = labels.transform(y_train)

numeric_columns = [
    "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"
]

# DictVectorizer recibe un diccionario por pingüino.
one_hot = make_pipeline(
    FunctionTransformer(DataFrame.to_dict, kw_args={"orient": "records"}),
    DictVectorizer(sparse=False),
)
preprocessing = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_columns),
    ("categorical", one_hot, ["island", "sex"]),
])

models = {
    "logistic": LogisticRegression(max_iter=1000),
    "svm": SVC(),
    "tree": DecisionTreeClassifier(random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=5),
}

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

for name, classifier in models.items():
    pipeline = make_pipeline(clone(preprocessing), classifier)
    pipeline.fit(X_train, y_train_encoded)

    predicted_species = labels.inverse_transform(pipeline.predict(X_test))
    print(f"{name}: {accuracy_score(y_test, predicted_species):.1%} de aciertos")
    dump((pipeline, labels), model_dir / f"{name}.joblib")

# Guardamos dos ejemplares de especies distintas que quedaron fuera del entrenamiento.
examples = X_test.assign(species=y_test).drop_duplicates("species").head(2)
examples.to_json("examples.json", orient="records", indent=2)