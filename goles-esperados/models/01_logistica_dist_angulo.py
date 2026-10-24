"""Modelo 1: regresión logística con distancia y ángulo.

    logit P(gol) = b0 + b1 * distancia + b2 * angulo

Es la línea de base clásica (Pollard y Reep 1997; Rathke 2017). Se ajusta con
statsmodels sobre los partidos de entrenamiento de las ligas 2015/16 y se
predice sobre el test de ligas y sobre los Mundiales.

Salidas: results/coef_logistica_dist_angulo.csv,
         results/predicciones_logistica_dist_angulo{,_mundiales}.parquet,
         figures/superficie_xg_logistica.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from comun import (FIG, RES, VARS_BASE, cargar_ligas, cargar_mundiales, distancia_angulo, estilo,
                   filtrar_modelables, guardar_predicciones, media_cancha, particion)

NOMBRE = "logistica_dist_angulo"


def main():
    df = filtrar_modelables(cargar_ligas())
    test = particion(df)
    tr, te = df[~test], df[test]
    X = sm.add_constant(tr[VARS_BASE])
    fit = sm.Logit(tr["gol"], X).fit(disp=0)
    print(fit.summary2().tables[1].round(4))

    coef = fit.summary2().tables[1].rename(columns={"Coef.": "coef", "Std.Err.": "se", "[0.025": "ic_inf",
                                                    "0.975]": "ic_sup", "P>|z|": "p"})
    coef["odds_ratio"] = np.exp(coef["coef"])
    coef.to_csv(RES / f"coef_{NOMBRE}.csv")

    mund = filtrar_modelables(cargar_mundiales())
    guardar_predicciones(NOMBRE, te, fit.predict(sm.add_constant(te[VARS_BASE])),
                         (mund, fit.predict(sm.add_constant(mund[VARS_BASE]))))

    # Superficie de xG sobre la mitad de cancha
    estilo()
    gx, gy = np.meshgrid(np.linspace(0, 80, 321), np.linspace(60, 120, 241))
    d, a = distancia_angulo(gy.ravel(), gx.ravel())
    p = fit.predict(np.column_stack([np.ones_like(d), d, a])).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    im = ax.pcolormesh(gx, gy, p, cmap="viridis", vmin=0, vmax=0.5, shading="auto", rasterized=True)
    cs = ax.contour(gx, gy, p, levels=[0.05, 0.1, 0.2, 0.3], colors="white", linewidths=0.6)
    ax.clabel(cs, fmt=lambda v: f"{v:.2f}", fontsize=6.5)
    media_cancha(ax, color="#dddddd")
    ax.set_title("Solo dentro del área el xG supera 0,10")
    c = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.01); c.set_label("xG predicho")
    fig.savefig(FIG / "superficie_xg_logistica.png"); plt.close(fig)


if __name__ == "__main__":
    main()
