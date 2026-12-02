"""Предсказание для случайных объектов из датасета с помощью сохранённой модели.

Запуск:  python src/predict.py
"""
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parent.parent


def main():
    bundle = joblib.load(ROOT / "models" / "best_model.joblib")
    model, classes = bundle["model"], bundle["classes"]

    X, y = load_breast_cancer(as_frame=True, return_X_y=True)
    sample = X.sample(5, random_state=1)
    probs = model.predict_proba(sample)
    for (idx, _), p in zip(sample.iterrows(), probs):
        label = classes[p.argmax()]
        print(f"объект #{idx}: {label} (уверенность {p.max():.1%}), реально: {classes[y[idx]]}")


if __name__ == "__main__":
    main()
