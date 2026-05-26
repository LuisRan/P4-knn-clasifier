"""
distances.py
------------
Funciones de distancia implementadas desde cero. Se incluyen las tres
distancias requeridas (Euclidiana, Manhattan, Chebyshev) y dos más que no
pertenecen a la familia de Minkowski (Coseno y Canberra), tal como
sugiere el enunciado de la práctica.

Todas las funciones reciben dos vectores numpy de la misma longitud
y devuelven un escalar. No se utiliza ninguna biblioteca de aprendizaje
automático: solo numpy para operaciones vectoriales básicas.
"""

import numpy as np


def euclidean(a, b):
    """Distancia Euclidiana: raíz de la suma de cuadrados de diferencias.
    Caso particular de Minkowski con p=2."""
    return np.sqrt(np.sum((a - b) ** 2))


def manhattan(a, b):
    """Distancia Manhattan (taxicab): suma de valores absolutos de
    diferencias. Caso particular de Minkowski con p=1."""
    return np.sum(np.abs(a - b))


def chebyshev(a, b):
    """Distancia Chebyshev: máximo de las diferencias absolutas.
    Caso límite de Minkowski cuando p tiende a infinito."""
    return np.max(np.abs(a - b))


def cosine(a, b):
    """Distancia coseno: 1 menos la similitud coseno.
    NO pertenece a la familia de Minkowski porque mide ángulo
    entre vectores en lugar de diferencias por componente."""
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 1.0
    return 1.0 - np.dot(a, b) / denom


def canberra(a, b):
    """Distancia de Canberra: suma ponderada de diferencias absolutas
    normalizadas por la suma de los valores absolutos. NO pertenece a
    Minkowski. Es sensible a cambios pequeños cerca del cero."""
    num = np.abs(a - b)
    den = np.abs(a) + np.abs(b)
    # Donde el denominador es cero, ambos términos son cero
    mask = den != 0
    return np.sum(num[mask] / den[mask])


# Diccionario de funciones disponibles para el usuario final
DISTANCES = {
    'euclidean': euclidean,
    'manhattan': manhattan,
    'chebyshev': chebyshev,
    'cosine': cosine,
    'canberra': canberra,
}
