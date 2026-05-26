"""
validation.py
-------------
Métodos de validación implementados desde cero:
  - Leave One Out (LOO).
  - 10-Fold Cross-Validation estratificada.
  - Hold Out 70/30 estratificado.

Todos los métodos devuelven la precisión (accuracy) promedio. Se usa una
semilla fija para que los experimentos sean reproducibles.
"""

import numpy as np


def accuracy(y_true, y_pred):
    """Proporción de aciertos. Métrica básica para comparación."""
    return float(np.mean(np.array(y_true) == np.array(y_pred)))


def leave_one_out(clf_factory, X, y):
    """Leave One Out.

    Para cada muestra del dataset entrena con las N-1 restantes y predice
    sobre la muestra excluida. Devuelve la precisión global.
    """
    n = len(X)
    correct = 0
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_train, y_train = X[mask], y[mask]
        X_test, y_test = X[i:i+1], y[i:i+1]
        clf = clf_factory()
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        if pred[0] == y_test[0]:
            correct += 1
    return correct / n


def _stratified_folds(y, k, seed=42):
    """Construye k particiones manteniendo la proporción de clases.

    Devuelve una lista de arreglos de índices, uno por pliegue.
    Esto es necesario en datasets desbalanceados como Wine, donde
    un split aleatorio puro podría dejar una clase sin representar.
    """
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    classes = np.unique(y)
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        # Distribución round-robin de los índices de la clase entre folds.
        for i, sample_idx in enumerate(idx):
            folds[i % k].append(sample_idx)
    return [np.array(f) for f in folds]


def k_fold_cv(clf_factory, X, y, k=10, seed=42):
    """K-Fold Cross-Validation estratificada.

    Para cada pliegue, entrena con los k-1 restantes y evalúa en el
    pliegue actual. Devuelve la precisión promedio entre pliegues.
    """
    folds = _stratified_folds(y, k, seed=seed)
    accuracies = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        clf = clf_factory()
        clf.fit(X[train_idx], y[train_idx])
        pred = clf.predict(X[test_idx])
        accuracies.append(accuracy(y[test_idx], pred))
    return float(np.mean(accuracies))


def hold_out(clf_factory, X, y, train_ratio=0.7, seed=42):
    """Hold Out estratificado.

    Por defecto deja 70% para entrenamiento y 30% para prueba. La
    estratificación garantiza que ambas particiones contengan
    aproximadamente la misma proporción de cada clase que el dataset
    original.
    """
    rng = np.random.RandomState(seed)
    train_idx, test_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_train = int(round(len(idx) * train_ratio))
        train_idx.extend(idx[:n_train])
        test_idx.extend(idx[n_train:])
    train_idx, test_idx = np.array(train_idx), np.array(test_idx)
    clf = clf_factory()
    clf.fit(X[train_idx], y[train_idx])
    pred = clf.predict(X[test_idx])
    return accuracy(y[test_idx], pred)
