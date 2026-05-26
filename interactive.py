"""
interactive.py
--------------
Interfaz interactiva por línea de comandos. Permite al usuario elegir
clasificador, función de distancia y método de validación, y muestra
la precisión obtenida sobre el dataset Wine.

Ejemplo de uso:
    python interactive.py
"""

import numpy as np
import pandas as pd
from classifiers import build_classifier
from validation import leave_one_out, k_fold_cv, hold_out
from distances import DISTANCES


def menu(title, options):
    print(f"\n{title}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}) {opt}")
    while True:
        try:
            choice = int(input("Selección: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
        except ValueError:
            pass
        print("Opción inválida, intenta de nuevo.")


def main():
    # Carga y estandarización (igual que main.py)
    # wine.data viene sin encabezados y con la columna de clase al inicio.
    COLS = ['class', 'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash',
            'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols',
            'proanthocyanins', 'color_intensity', 'hue',
            'od280/od315_of_diluted_wines', 'proline']
    df = pd.read_csv('wine.data', names=COLS)
    df = df[COLS[1:] + ['class']]
    X: np.ndarray = df.iloc[:, :-1].to_numpy(dtype=float)
    y: np.ndarray = df['class'].to_numpy(dtype=int)
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    print("=" * 60)
    print(" Clasificación Wine — sesión interactiva")
    print("=" * 60)
    print(f"Dataset: {X.shape[0]} muestras × {X.shape[1]} atributos, "
          f"{len(np.unique(y))} clases.")

    classifiers = ['euclidean', '1NN', '3NN', '5NN', '7NN', '9NN', '11NN']
    distances = list(DISTANCES.keys())
    validations = {
        'Leave One Out': leave_one_out,
        '10-Fold Cross-Validation': k_fold_cv,
        'Hold Out 70/30': hold_out,
    }

    clf_name = menu("Elige el clasificador:", classifiers)
    if clf_name == 'euclidean':
        dist_name = 'euclidean'   # El clasificador Euclidiano no admite otras.
        print("(El clasificador Euclidiano usa distancia al centroide; "
              "no requiere función de distancia adicional.)")
    else:
        dist_name = menu("Elige la función de distancia:", distances)
    val_name = menu("Elige el método de validación:", list(validations))

    factory = lambda: build_classifier(clf_name, distance=dist_name)
    print(f"\nEjecutando {clf_name} con distancia '{dist_name}' "
          f"usando {val_name}...")
    acc = validations[val_name](factory, X, y)
    print(f"\n>>> Precisión: {acc * 100:.2f}% <<<")


if __name__ == '__main__':
    main()