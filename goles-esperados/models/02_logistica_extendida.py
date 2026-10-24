"""Modelo 2: regresión logística extendida.

Agrega a distancia y ángulo el log de la distancia, la parte del cuerpo y sus
interacciones con la geometría, el tipo de remate y de jugada, la técnica, las
marcas de contexto (de primera, mano a mano, arco vacío, tras gambeta, bajo
presión) y el tipo de pase previo. Se ajustan dos variantes:

  * logistica_extendida      solo datos de eventos
  * logistica_extendida_ff   + variables del freeze frame (defensores en el
                             cono, rivales a < 3 m, posición del arquero)

Salidas: results/coef_logistica_extendida{,_ff}.csv,
         results/predicciones_logistica_extendida{,_ff}{,_mundiales}.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import statsmodels.api as sm

from comun import (RES, VARS_EXT_CAT, VARS_EXT_NUM, VARS_FF, cargar_ligas, cargar_mundiales,
                   filtrar_modelables, guardar_predicciones, matriz_diseno, particion)


def interacciones(X):
    X = X.copy()
    X["cabeza_x_distancia"] = X["cabeza"] * X["distancia"]
    X["cabeza_x_angulo"] = X["cabeza"] * X["angulo"]
    X["distancia_x_angulo"] = X["distancia"] * X["angulo"]
    return X


def ajustar(nombre, num, tr, te, mund):
    Xtr, med = matriz_diseno(tr, num, VARS_EXT_CAT)
    Xte, _ = matriz_diseno(te, num, VARS_EXT_CAT, med)
    Xmu, _ = matriz_diseno(mund, num, VARS_EXT_CAT, med)
    Xtr, Xte, Xmu = (sm.add_constant(interacciones(x), has_constant="add") for x in (Xtr, Xte, Xmu))
    Xte, Xmu = Xte[Xtr.columns], Xmu[Xtr.columns]
    fit = sm.Logit(tr["gol"].values, Xtr).fit(disp=0, maxiter=200, method="newton")
    t = fit.summary2().tables[1].rename(columns={"Coef.": "coef", "Std.Err.": "se", "[0.025": "ic_inf",
                                                 "0.975]": "ic_sup", "P>|z|": "p"})
    t["odds_ratio"] = np.exp(t["coef"])
    t.to_csv(RES / f"coef_{nombre}.csv")
    print(nombre, "convergió:", fit.mle_retvals["converged"], "| pseudo-R2:", round(fit.prsquared, 4),
          "| n_par:", Xtr.shape[1])
    guardar_predicciones(nombre, te, fit.predict(Xte), (mund, fit.predict(Xmu)))


def main():
    df = filtrar_modelables(cargar_ligas())
    test = particion(df)
    tr, te = df[~test], df[test]
    mund = filtrar_modelables(cargar_mundiales())
    ajustar("logistica_extendida", VARS_EXT_NUM, tr, te, mund)
    ajustar("logistica_extendida_ff", VARS_EXT_NUM + VARS_FF, tr, te, mund)


if __name__ == "__main__":
    main()
