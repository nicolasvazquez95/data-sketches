"""Modelo 4: gradient boosting de árboles (LightGBM).

Dos variantes con las mismas variables que la logística extendida:

  * boosting      solo datos de eventos
  * boosting_ff   + variables del freeze frame

LightGBM maneja los faltantes y las categóricas de forma nativa. Los
hiperparámetros se eligen con una grilla chica y validación cruzada agrupada
por partido (GroupKFold, 5 particiones) con early stopping sobre la log-loss;
el modelo final se reentrena en todo el conjunto de entrenamiento con el número
medio de árboles de la mejor configuración.

Salidas: results/predicciones_boosting{,_ff}{,_mundiales}.parquet,
         results/cv_boosting{,_ff}.csv, results/importancias_boosting{,_ff}.csv
"""
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from comun import (CATEGORIAS, RES, SEED, VARS_EXT_CAT, VARS_EXT_NUM, VARS_FF, cargar_ligas,
                   cargar_mundiales, filtrar_modelables, guardar_predicciones, particion)

warnings.filterwarnings("ignore", message=".*eval_set.*")
GRILLA = dict(num_leaves=[3, 5, 7, 15], min_child_samples=[50, 200], learning_rate=[0.03])
BASE = dict(objective="binary", subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, n_estimators=3000, random_state=SEED, verbose=-1, n_jobs=4)


def preparar(df, cols):
    X = df[cols].copy()
    for c in VARS_EXT_CAT:
        X[c] = pd.Categorical(X[c], categories=CATEGORIAS[c])
    return X


def ajustar(nombre, cols, tr, te, mund):
    Xtr, y, g = preparar(tr, cols), tr["gol"].values, tr["match_id"].values
    filas = []
    for nl, mcs, lr in product(*GRILLA.values()):
        best, iters = [], []
        for itr, iva in GroupKFold(n_splits=5).split(Xtr, y, g):
            m = lgb.LGBMClassifier(**BASE, num_leaves=nl, min_child_samples=mcs, learning_rate=lr)
            m.fit(Xtr.iloc[itr], y[itr], eval_set=[(Xtr.iloc[iva], y[iva])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            best.append(m.best_score_["valid_0"]["binary_logloss"]); iters.append(m.best_iteration_)
        filas.append(dict(num_leaves=nl, min_child_samples=mcs, learning_rate=lr,
                          logloss_cv=np.mean(best), sd=np.std(best), n_arboles=int(np.mean(iters))))
        print(nombre, filas[-1])
    cv = pd.DataFrame(filas).sort_values("logloss_cv"); cv.to_csv(RES / f"cv_{nombre}.csv", index=False)
    b = cv.iloc[0]
    params = {**BASE, "num_leaves": int(b.num_leaves), "min_child_samples": int(b.min_child_samples),
              "learning_rate": float(b.learning_rate), "n_estimators": int(b.n_arboles)}
    m = lgb.LGBMClassifier(**params).fit(Xtr, y)
    imp = pd.DataFrame({"variable": cols, "ganancia": m.booster_.feature_importance("gain")})
    imp["ganancia_rel"] = imp["ganancia"] / imp["ganancia"].sum()
    imp.sort_values("ganancia", ascending=False).to_csv(RES / f"importancias_{nombre}.csv", index=False)
    guardar_predicciones(nombre, te, m.predict_proba(preparar(te, cols))[:, 1],
                         (mund, m.predict_proba(preparar(mund, cols))[:, 1]))


def main():
    df = filtrar_modelables(cargar_ligas())
    test = particion(df)
    tr, te = df[~test], df[test]
    mund = filtrar_modelables(cargar_mundiales())
    ev = [c for c in VARS_EXT_NUM if c != "log_distancia"] + VARS_EXT_CAT
    ajustar("boosting", ev, tr, te, mund)
    ajustar("boosting_ff", ev + VARS_FF, tr, te, mund)


if __name__ == "__main__":
    main()
