"""
Validación cruzada Caso C <-> Caso D regenerado.
Uso: python validar_caso_D.py
Ajustar las rutas de PATH_C / PATH_D según tu entorno.
"""
import pandas as pd
import numpy as np

PATH_C = 'pipeline/datasets/caso_C_sintetico_adj_mono.csv'
PATH_D = 'pipeline/datasets/caso_D_sintetico_custom.csv'

C = pd.read_csv(PATH_C, sep=';', header=None)
D = pd.read_csv(PATH_D, sep=';', header=0)

sig_C = C.iloc[:, 432:1276].values   # 844 sigma, Caso C sin header
sig_D = D.iloc[:, 208:1052].values   # 844 sigma, Caso D con header (sin NormaL2)

print(f"Shapes: C={sig_C.shape}, D={sig_D.shape}")
# Solo comparar las primeras N filas de D
N = sig_D.shape[0]
assert sig_C[:N].shape == sig_D.shape, f"Dimensiones no coinciden: C[:{N}]={sig_C[:N].shape} vs D={sig_D.shape}"

identicas = np.array_equal(sig_C[:N], sig_D)
print(f"sigma identicas C<->D (primeras {N} filas): {identicas}")
if not identicas:
    diffs = np.sum(sig_C[:N] != sig_D)
    print(f"Diferencias: {diffs} / {sig_C[:N].size}")

# Balance 6 categorias x 20k (orden en D = orden en C)
categorias = ['filiforme', 'concave', 'star', 'dominant', 'near_boundary', 'close_pair']
for i, forma in enumerate(categorias):
    ini, fin = i * 20000, (i + 1) * 20000
    n_obj_unicas = np.array([len(np.unique(r[r > 1])) for r in sig_C[ini:fin]])
    print(f"  {forma}: filas {ini}-{fin-1} -> objetos_unicos/fila (min={n_obj_unicas.min()}, max={n_obj_unicas.max()})")

# NaN / Inf en voltajes de D
v_D = D.iloc[:, 0:208].values
print(f"NaN en V(D): {np.isnan(v_D).sum()} | Inf en V(D): {np.isinf(v_D).sum()}")

print("\nResultado final:", "APROBADO" if identicas else "FALLIDO - revisar script .m")
