"""
plot_results.py
---------------
Genera gráficas comparativas de los resultados experimentales.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Tabla 1: clasificadores x métodos de validación
t1 = pd.read_csv('resultados_euclidiana.csv')
classifiers = t1['Clasificador'].values
val_methods = [c for c in t1.columns if c != 'Clasificador']

x = np.arange(len(classifiers))
width = 0.25
colors_v = ['#264653', '#2A9D8F', '#E76F51']

fig, ax = plt.subplots(figsize=(10, 5.5))
for i, method in enumerate(val_methods):
    vals = t1[method].values * 100
    bars = ax.bar(x + i * width, vals, width, label=method,
                  color=colors_v[i], edgecolor='black', linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f'{v:.1f}',
                ha='center', fontsize=7.5)

ax.set_xticks(x + width)
ax.set_xticklabels(classifiers)
ax.set_ylim(90, 100)
ax.set_ylabel('Precisión (%)')
ax.set_xlabel('Clasificador')
ax.set_title('Resultados por clasificador y método de validación (distancia Euclidiana)',
             fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('figures/04_results_validation.png', dpi=130)
plt.close()


# Tabla 2: KNN x distancias
t2 = pd.read_csv('resultados_distancias.csv')
knn_clfs = t2['Clasificador'].values
distances = [c for c in t2.columns if c != 'Clasificador']

x = np.arange(len(knn_clfs))
width = 0.16
colors_d = ['#1D3557', '#457B9D', '#A8DADC', '#F1A208', '#E63946']

fig, ax = plt.subplots(figsize=(11, 5.5))
for i, d in enumerate(distances):
    vals = t2[d].values * 100
    bars = ax.bar(x + i * width, vals, width, label=d,
                  color=colors_d[i], edgecolor='black', linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f'{v:.1f}',
                ha='center', fontsize=6.5, rotation=0)

ax.set_xticks(x + 2 * width)
ax.set_xticklabels(knn_clfs)
ax.set_ylim(90, 100)
ax.set_ylabel('Precisión (%)')
ax.set_xlabel('Clasificador KNN')
ax.set_title('Resultados KNN por función de distancia (validación 10-Fold CV)',
             fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.legend(loc='lower right', ncol=5, fontsize=9)
plt.tight_layout()
plt.savefig('figures/05_results_distances.png', dpi=130)
plt.close()

print("Figuras generadas: 04_results_validation.png, 05_results_distances.png")
