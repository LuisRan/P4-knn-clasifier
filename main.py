"""
main.py
-------
Ejecuta los experimentos completos de la práctica:

  Clasificadores  : Euclidiano, 1NN, 3NN, 5NN, 7NN, 9NN, 11NN
  Distancias      : Euclidiana, Manhattan, Chebyshev, Coseno, Canberra
  Validaciones    : Leave One Out, 10-Fold Cross-Validation, Hold Out 70/30

Genera dos tablas comparativas:
  - resultados_euclidiana.csv : tabla principal con distancia Euclidiana
                                para todos los clasificadores.
  - resultados_distancias.csv : comparativa cruzada (clasificador x distancia)
                                empleando 10-Fold como método de validación.

Los datos numéricos del dataset se estandarizan (Z-score) antes de
clasificar, porque los atributos tienen escalas muy distintas
(p. ej. proline ~750 vs hue ~1) y los métodos basados en distancia
serían dominados por los atributos de mayor magnitud.
"""

import numpy as np
import pandas as pd
import time

from classifiers import build_classifier
from validation import leave_one_out, k_fold_cv, hold_out
from distances import DISTANCES


# ------------------------------------------------------------------
# 1. Carga y preparación de los datos
# ------------------------------------------------------------------
# wine.data viene sin encabezados y con la columna de clase al inicio.
# La movemos al final para mantener el resto del código simple.
COLS = ['class', 'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash',
        'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols',
        'proanthocyanins', 'color_intensity', 'hue',
        'od280/od315_of_diluted_wines', 'proline']
df = pd.read_csv('wine.data', names=COLS)
df = df[COLS[1:] + ['class']]
X: np.ndarray = df.iloc[:, :-1].to_numpy(dtype=float)
y: np.ndarray = df['class'].to_numpy(dtype=int)

# Estandarización Z-score (media=0, desviación=1 por atributo).
# Imprescindible para que los atributos de gran magnitud no dominen
# las distancias.
mu = X.mean(axis=0)
sigma = X.std(axis=0)
X_std = (X - mu) / sigma

print(f"Dataset cargado: {X.shape[0]} muestras, {X.shape[1]} atributos, "
      f"{len(np.unique(y))} clases.\n")

CLASSIFIERS = ['euclidean', '1NN', '3NN', '5NN', '7NN', '9NN', '11NN']
VALIDATION_METHODS = {
    'Leave One Out': leave_one_out,
    '10-Fold CV':    k_fold_cv,
    'Hold Out 70/30': hold_out,
}


# ------------------------------------------------------------------
# 2. Tabla principal: clasificadores x métodos de validación
#    (con distancia Euclidiana por defecto)
# ------------------------------------------------------------------
print("=" * 78)
print(" TABLA 1. Clasificadores × Métodos de validación (distancia Euclidiana)")
print("=" * 78)

rows = []
header = f"{'Clasificador':<14} | " + " | ".join(f"{m:^16}" for m in VALIDATION_METHODS)
print(header)
print("-" * len(header))

for clf_name in CLASSIFIERS:
    row: dict[str, object] = {'Clasificador': clf_name}
    cells = [f"{clf_name:<14}"]
    for val_name, val_fn in VALIDATION_METHODS.items():
        factory = (lambda n=clf_name: build_classifier(n, distance='euclidean'))
        t0 = time.time()
        acc = val_fn(factory, X_std, y)
        dt = time.time() - t0
        row[val_name] = acc
        cells.append(f"{acc*100:6.2f}% ({dt:5.2f}s)")
    print(" | ".join(cells))
    rows.append(row)

table1 = pd.DataFrame(rows)
table1.to_csv('resultados_euclidiana.csv', index=False)


# ------------------------------------------------------------------
# 3. Tabla cruzada: clasificadores x distancias (validación 10-Fold)
#    Solo aplica a los clasificadores KNN; el Euclidiano usa siempre
#    distancia euclidiana al centroide.
# ------------------------------------------------------------------
print("\n" + "=" * 78)
print(" TABLA 2. Clasificadores KNN × Funciones de distancia (10-Fold CV)")
print("=" * 78)

knn_classifiers = [c for c in CLASSIFIERS if c.endswith('NN')]
distance_names = list(DISTANCES.keys())

rows2 = []
header = f"{'Clasificador':<10} | " + " | ".join(f"{d:^10}" for d in distance_names)
print(header)
print("-" * len(header))

for clf_name in knn_classifiers:
    row: dict[str, object] = {'Clasificador': clf_name}
    cells = [f"{clf_name:<10}"]
    for dist_name in distance_names:
        factory = (lambda n=clf_name, d=dist_name: build_classifier(n, distance=d))
        acc = k_fold_cv(factory, X_std, y, k=10)
        row[dist_name] = acc
        cells.append(f"{acc*100:8.2f}%")
    print(" | ".join(cells))
    rows2.append(row)

table2 = pd.DataFrame(rows2)
table2.to_csv('resultados_distancias.csv', index=False)


# ------------------------------------------------------------------
# 4. Resumen final
# ------------------------------------------------------------------
print("\n" + "=" * 78)
print(" RESUMEN")
print("=" * 78)
stacked1 = table1.set_index('Clasificador').stack()
best_t1 = tuple(stacked1.idxmax())  # type: ignore[arg-type]
best_acc_t1 = float(stacked1.to_numpy().max())
print(f"Mejor combinación Tabla 1: {best_t1[0]} con {best_t1[1]} "
      f"→ {best_acc_t1*100:.2f}% de precisión.")

stacked2 = table2.set_index('Clasificador').stack()
best_t2 = tuple(stacked2.idxmax())  # type: ignore[arg-type]
best_acc_t2 = float(stacked2.to_numpy().max())
print(f"Mejor combinación Tabla 2: {best_t2[0]} con distancia '{best_t2[1]}' "
      f"→ {best_acc_t2*100:.2f}% de precisión.")

print("\nResultados guardados en resultados_euclidiana.csv y "
      "resultados_distancias.csv")