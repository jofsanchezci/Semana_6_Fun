"""Demostración de la Semana 6: evaluación de clasificadores.

Caso didáctico de detección de anomalías de red con datos sintéticos.
Para reproducir la configuración de clase:
    python -m pip install scikit-learn==1.8.0
    python evaluacion_modelos_ia_semana6.py
"""

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import time

SEMILLA = 42
ANOMALIA, NORMAL = 1, 0


def main():
    """Selecciona un modelo en desarrollo y mide su desempeño en prueba."""
    print("SEMANA 6 · Evaluación del desempeño de modelos de IA")
    print("Detección de anomalías de red con datos sintéticos\n")

    # 1. Reservar la prueba antes de comparar modelos.
    X, y = make_classification(
        n_samples=2000,
        n_features=8,
        n_informative=5,
        weights=[0.95, 0.05],
        flip_y=0,
        random_state=SEMILLA,
    )
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMILLA
    )
    print("1. Partición estratificada")
    print(f"   Desarrollo: {len(y_dev)} eventos y {sum(y_dev == ANOMALIA)} anomalías")
    print(f"   Prueba:     {len(y_test)} eventos y {sum(y_test == ANOMALIA)} anomalías")

    # 2. El Pipeline ajusta el escalado dentro de cada partición.
    candidatos = {
        "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression()),
        "Árbol de decisión": DecisionTreeClassifier(max_depth=4, random_state=SEMILLA),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    medias_f1 = {}

    print("\n2. Validación cruzada en desarrollo")
    print(f"   {'Modelo':<23} {'F1 medio':>9} {'Desv.':>8}")
    for nombre, modelo in candidatos.items():
        puntajes = cross_val_score(modelo, X_dev, y_dev, cv=cv, scoring="f1")
        medias_f1[nombre] = puntajes.mean()
        print(f"   {nombre:<23} {puntajes.mean():>9.3f} {puntajes.std():>8.3f}")

    elegido = max(medias_f1, key=medias_f1.get)
    print(f"   Seleccionado por F1 medio: {elegido}")

    # 3. Reentrenar con todo el conjunto de desarrollo y evaluar en prueba.
    # La selección y la regla de predicción ya quedaron fijadas.
    evaluados = {
        elegido: candidatos[elegido],
        "Línea base (clase mayoritaria)": DummyClassifier(strategy="most_frequent"),
    }
    etiquetas = [ANOMALIA, NORMAL]

    print("\n3. Evaluación en la prueba reservada")
    for nombre, modelo in evaluados.items():
        modelo.fit(X_dev, y_dev)
        prediccion = modelo.predict(X_test)
        matriz = confusion_matrix(y_test, prediccion, labels=etiquetas)
        vp, fn, fp, vn = matriz.ravel()

        print(f"\n   {nombre}")
        print("   Filas: valores reales. Columnas: valores predichos.")
        print(f"   {'':14} {'Anomalía':>10} {'Normal':>10}")
        print(f"   {'Anomalía':14} {vp:10d} {fn:10d}")
        print(f"   {'Normal':14} {fp:10d} {vn:10d}")
        print(f"   Detectadas: {vp} de {vp + fn}. Falsas alertas: {fp}.")

        # Mostrar más decimales para conservar la exactitud exacta de la prueba.
        print()
        print(
            classification_report(
                y_test,
                prediccion,
                labels=etiquetas,
                target_names=["Anomalía", "Normal"],
                digits=4,
                zero_division=0,
            )
        )

inicio=time.time()
if __name__ == "__main__":
    main()
fin=time.time()
print('El tiempo de ejecución total es: ', fin-inicio)
