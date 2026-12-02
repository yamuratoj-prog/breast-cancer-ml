"""Обучение и сравнение моделей для классификации опухолей (доброкачественная / злокачественная).

Запуск:  python src/train.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42


def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, list(data.target_names)


def build_models():
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False)),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    }


def main():
    X, y, class_names = load_data()
    print(f"Объектов: {X.shape[0]}, признаков: {X.shape[1]}")
    print("Баланс классов:\n", y.map(dict(enumerate(class_names))).value_counts(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    # 1. Сравнение моделей кросс-валидацией
    models = build_models()
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
        rows.append({"model": name, "cv_roc_auc_mean": scores.mean(), "cv_roc_auc_std": scores.std()})
        print(f"{name:20s} ROC-AUC (CV): {scores.mean():.4f} ± {scores.std():.4f}")
    results = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    results.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)

    # 2. Лучшая модель: обучение и оценка на отложенной выборке
    best_name = results.iloc[0]["model"]
    best = models[best_name].fit(X_train, y_train)
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    print(f"\nЛучшая модель: {best_name}")
    print(f"ROC-AUC на тесте: {roc_auc_score(y_test, proba):.4f}\n")
    print(classification_report(y_test, pred, target_names=class_names))

    # 3. Графики
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=class_names, cmap="Blues")
    plt.title(f"Confusion matrix: {best_name}")
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150)
    plt.close()

    rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE).fit(X_train, y_train)
    importances = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
    importances.sort_values().plot(kind="barh", figsize=(7, 5))
    plt.title("Топ-10 важных признаков (Random Forest)")
    plt.tight_layout()
    plt.savefig(ROOT / "reports" / "feature_importance.png", dpi=150)
    plt.close()

    # 4. Сохранение модели
    joblib.dump({"model": best, "features": list(X.columns), "classes": class_names},
                ROOT / "models" / "best_model.joblib")
    print("Модель сохранена в models/best_model.joblib")


if __name__ == "__main__":
    main()
