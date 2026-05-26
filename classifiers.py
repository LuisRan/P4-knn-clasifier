"""
classifiers.py
--------------
Implementación desde cero de los clasificadores:
  - Clasificador Euclidiano (mínima distancia al centroide de cada clase).
  - 1-NN, 3-NN, 5-NN, 7-NN, 9-NN, 11-NN con función de distancia parametrizable.

No se utiliza scikit-learn ni ninguna otra biblioteca de aprendizaje
automático. Únicamente numpy para operaciones vectoriales básicas.
"""

import numpy as np
from collections import Counter
from distances import DISTANCES, euclidean


class EuclideanClassifier:
    """Clasificador de mínima distancia al centroide.

    Para cada clase calcula el centroide (media aritmética por atributo)
    durante el entrenamiento. Una muestra nueva se asigna a la clase
    cuyo centroide está más cerca según distancia Euclidiana.
    """

    def __init__(self):
        self.centroids_ = {}
        self.classes_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        for c in self.classes_:
            self.centroids_[c] = X[y == c].mean(axis=0)
        return self

    def predict_one(self, x):
        best_class, best_dist = None, np.inf
        for c, centroid in self.centroids_.items():
            d = euclidean(x, centroid)
            if d < best_dist:
                best_dist = d
                best_class = c
        return best_class

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])


class KNNClassifier:
    """K-Nearest Neighbors implementado a mano.

    Parámetros
    ----------
    k : int
        Número de vecinos a considerar. Con k=1 se obtiene el 1-NN clásico.
    distance : str
        Nombre de la función de distancia. Debe estar en distances.DISTANCES.
    """

    def __init__(self, k=1, distance='euclidean'):
        if distance not in DISTANCES:
            raise ValueError(f"Distancia '{distance}' no soportada. "
                             f"Opciones: {list(DISTANCES.keys())}")
        self.k = k
        self.distance_name = distance
        self.distance_fn = DISTANCES[distance]
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        # KNN es perezoso: simplemente memoriza el conjunto de entrenamiento.
        self.X_train_ = X
        self.y_train_ = y
        return self

    def predict_one(self, x):
        # Calcula la distancia a todos los puntos de entrenamiento.
        distances = np.array([self.distance_fn(x, xi) for xi in self.X_train_])
        # Toma los índices de los k más cercanos.
        nearest_idx = np.argsort(distances)[:self.k]
        nearest_labels = self.y_train_[nearest_idx]
        # Voto mayoritario. En empate gana la primera clase encontrada
        # (que Counter ordena por frecuencia y luego por orden de inserción).
        return Counter(nearest_labels).most_common(1)[0][0]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])


def build_classifier(name, distance='euclidean'):
    """Fábrica que construye el clasificador según su nombre.

    Nombres aceptados: 'euclidean', '1NN', '3NN', '5NN', '7NN', '9NN', '11NN'.
    El parámetro `distance` solo aplica para variantes KNN.
    """
    if name == 'euclidean':
        return EuclideanClassifier()
    if name.endswith('NN'):
        k = int(name[:-2])
        return KNNClassifier(k=k, distance=distance)
    raise ValueError(f"Clasificador desconocido: {name}")
