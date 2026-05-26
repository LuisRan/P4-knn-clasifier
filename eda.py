"""
eda.py
------
Análisis Exploratorio de Datos (EDA) del dataset Wine de UCI.

Genera:
  - Reporte de filas y columnas.
  - Distribución de clases.
  - Estadística fundamental (media y desviación estándar) por atributo.
  - Gráficas 2D con pares de atributos coloreados por clase.
  - Matriz de correlación.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs('figures', exist_ok=True)

# ------------------------------------------------------------------
# 1. Carga del dataset
# ------------------------------------------------------------------
# wine.data viene sin encabezados y con la columna de clase al inicio.
# La movemos al final para mantener el resto del código simple.
COLS = ['class', 'alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash',
        'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols',
        'proanthocyanins', 'color_intensity', 'hue',
        'od280/od315_of_diluted_wines', 'proline']
df = pd.read_csv('wine.data', names=COLS)
df = df[COLS[1:] + ['class']]
print("=" * 60)
print("ANÁLISIS EXPLORATORIO - DATASET WINE (UCI ML Repository)")
print("=" * 60)

# ------------------------------------------------------------------
# 2. Número de filas y columnas
# ------------------------------------------------------------------
print(f"\nFilas: {df.shape[0]}")
print(f"Columnas: {df.shape[1]} ({df.shape[1]-1} atributos + 1 clase)")
print(f"Valores faltantes: {df.isna().sum().sum()}")

# ------------------------------------------------------------------
# 3. Distribución de clases
# ------------------------------------------------------------------
print("\nDistribución de clases:")
class_dist = df['class'].value_counts().sort_index()
for c, n in class_dist.items():
    pct = 100 * n / len(df)
    print(f"  Clase {c}: {n:3d} instancias  ({pct:.1f}%)")

# Gráfica de la distribución
fig, ax = plt.subplots(figsize=(6, 4))
colors = ['#E63946', '#457B9D', '#2A9D8F']
labels = class_dist.index.astype(str).to_numpy()
counts = class_dist.to_numpy()
ax.bar(labels, counts, color=colors, edgecolor='black')
for i, v in enumerate(counts):
    ax.text(i, v + 1, str(v), ha='center', fontweight='bold')
ax.set_xlabel('Clase (cultivar)')
ax.set_ylabel('Número de instancias')
ax.set_title('Distribución de clases — Dataset Wine')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('figures/01_class_distribution.png', dpi=130)
plt.close()

# ------------------------------------------------------------------
# 4. Estadística fundamental (media y desviación estándar)
# ------------------------------------------------------------------
print("\nEstadística fundamental por atributo:")
print(f"{'Atributo':<32} {'Media':>12} {'Std':>12}")
print("-" * 58)
stats_rows = []
for col in df.columns[:-1]:
    mean = df[col].mean()
    std = df[col].std()
    print(f"{col:<32} {mean:>12.4f} {std:>12.4f}")
    stats_rows.append({'attribute': col, 'mean': mean, 'std': std})
stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv('figures/stats.csv', index=False)

# ------------------------------------------------------------------
# 5. Gráficas 2D: pares de atributos coloreados por clase
# ------------------------------------------------------------------
# Selección de pares informativos (atributos con buena separación
# entre clases según la literatura del dataset).
pairs = [
    ('flavanoids',   'proline'),
    ('alcohol',      'color_intensity'),
    ('total_phenols','flavanoids'),
    ('hue',          'od280/od315_of_diluted_wines'),
]

fig, axes = plt.subplots(2, 2, figsize=(11, 9))
class_colors = {1: '#E63946', 2: '#457B9D', 3: '#2A9D8F'}
class_markers = {1: 'o', 2: 's', 3: '^'}
for ax, (x_attr, y_attr) in zip(axes.flat, pairs):
    for c in sorted(df['class'].unique()):
        sub = df[df['class'] == c]
        ax.scatter(sub[x_attr], sub[y_attr],
                   c=class_colors[c], marker=class_markers[c],
                   s=45, edgecolor='black', linewidth=0.5,
                   alpha=0.8, label=f'Clase {c}')
    ax.set_xlabel(x_attr)
    ax.set_ylabel(y_attr)
    ax.set_title(f'{x_attr} vs {y_attr}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
plt.suptitle('Pares de atributos coloreados por clase', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/02_pairs_scatter.png', dpi=130)
plt.close()

# ------------------------------------------------------------------
# 6. Matriz de correlación (extra, ayuda a entender redundancia)
# ------------------------------------------------------------------
corr = df.iloc[:, :-1].corr()
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(corr.columns, fontsize=8)
corr_vals = corr.to_numpy()
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        val = corr_vals[i, j]
        ax.text(j, i, f'{val:.2f}',
                ha='center', va='center', fontsize=6,
                color='white' if abs(val) > 0.5 else 'black')
plt.colorbar(im, ax=ax, label='Coeficiente de correlación')
ax.set_title('Matriz de correlación entre atributos', fontweight='bold')
plt.tight_layout()
plt.savefig('figures/03_correlation_matrix.png', dpi=130)
plt.close()

print("\nGráficas generadas en ./figures/:")
print("  01_class_distribution.png")
print("  02_pairs_scatter.png")
print("  03_correlation_matrix.png")