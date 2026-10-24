"""Modelo 3: modelo aditivo generalizado (GAM) logístico.

Reemplaza los términos lineales de las variables continuas por B-splines
cúbicos (SplineTransformer, 6 nodos) y agrega un término de producto tensorial
distancia x ángulo para capturar su interacción. Las variables binarias y
categóricas entran linealmente. Se usa el conjunto completo de variables
(eventos + freeze frame) y una penalización L2 cuyo nivel se elige por
validación cruzada agrupada por partido (GroupKFold, 5 particiones, log-loss).

Salidas: results/predicciones_gam{,_mundiales}.parquet, results/cv_gam.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from comun import (RES, VARS_EXT_CAT, VARS_EXT_NUM, VARS_FF, cargar_ligas, cargar_mundiales,
                   filtrar_modelables, guardar_predicciones, matriz_diseno, particion)

NOMBRE = "gam"
SUAVES = ["distancia", "angulo", "dist_rival_cercano", "arquero_dist_arco", "arquero_dist_remate"]


def construir(C):
    tensor = make_pipeline(SplineTransformer(n_knots=5, degree=3),
                           PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
    pre = ColumnTransformer([
        ("splines", SplineTransformer(n_knots=6, degree=3, extrapolation="linear"), SUAVES),
        ("tensor", tensor, ["distancia", "angulo"]),
    ], remainder="passthrough")
    return make_pipeline(pre, StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def main():
    df = filtrar_modelables(cargar_ligas())
    test = particion(df)
    tr, te = df[~test], df[test]
    mund = filtrar_modelables(cargar_mundiales())
    num = [c for c in VARS_EXT_NUM if c != "log_distancia"] + VARS_FF
    Xtr, med = matriz_diseno(tr, num, VARS_EXT_CAT)
    Xte, _ = matriz_diseno(te, num, VARS_EXT_CAT, med)
    Xmu, _ = matriz_diseno(mund, num, VARS_EXT_CAT, med)
    Xte, Xmu = Xte[Xtr.columns], Xmu[Xtr.columns]
    y, g = tr["gol"].values, tr["match_id"].values

    filas = []
    for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0]:
        ll = []
        for itr, iva in GroupKFold(n_splits=5).split(Xtr, y, g):
            m = construir(C).fit(Xtr.iloc[itr], y[itr])
            ll.append(log_loss(y[iva], m.predict_proba(Xtr.iloc[iva])[:, 1]))
        filas.append(dict(C=C, logloss_cv=np.mean(ll), sd=np.std(ll)))
        print(filas[-1])
    cv = pd.DataFrame(filas); cv.to_csv(RES / "cv_gam.csv", index=False)
    C = float(cv.loc[cv["logloss_cv"].idxmin(), "C"])
    print("C elegido:", C)
    m = construir(C).fit(Xtr, y)
    guardar_predicciones(NOMBRE, te, m.predict_proba(Xte)[:, 1], (mund, m.predict_proba(Xmu)[:, 1]))


if __name__ == "__main__":
    main()
