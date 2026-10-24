"""Construye las variables explicativas y genera el análisis exploratorio.

Entradas:  data/processed/remates_{ligas_1516,mundiales}.parquet
Salidas:   data/processed/features_{ligas_1516,mundiales}.parquet
           results/descriptivos.csv
           figures/mapa_remates.png, figures/gol_vs_distancia_angulo.png,
           figures/tasa_gol_por_competicion.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

from comun import FIG, PROC, RES, construir_features, estilo, filtrar_modelables, media_cancha


def ic_binomial(k, n, a=0.05):
    """Intervalo de Clopper-Pearson."""
    lo = np.where(k > 0, beta.ppf(a / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - a / 2, k + 1, n - k), 1.0)
    return lo, hi


def descriptivos(df):
    filas = []
    for comp, g in df.groupby("competicion", sort=False):
        g = g[g["period"] < 5]
        pen = g[g["shot_type"] == "Penalty"]
        m = filtrar_modelables(g)
        filas.append(dict(
            competicion=comp, grupo=g["grupo"].iloc[0], partidos=g["match_id"].nunique(),
            remates_sin_penal=len(m), goles_sin_penal=int(m["gol"].sum()),
            tasa_gol=round(m["gol"].mean(), 4), xg_statsbomb_medio=round(m["statsbomb_xg"].mean(), 4),
            remates_por_partido=round(len(m) / g["match_id"].nunique(), 2),
            distancia_media_m=round(m["distancia"].mean(), 2), pct_cabeza=round(100 * m["cabeza"].mean(), 1),
            pct_ff_disponible=round(100 * m["ff_disponible"].mean(), 1),
            penales=len(pen), goles_penal=int(pen["gol"].sum()),
            tasa_penal=round(pen["gol"].mean(), 3) if len(pen) else np.nan,
            xg_statsbomb_penal=round(pen["statsbomb_xg"].mean(), 3) if len(pen) else np.nan,
        ))
    return pd.DataFrame(filas)


def fig_mapa(m):
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.5))
    fig.subplots_adjust(wspace=0.25)
    kw = dict(gridsize=(26, 13), extent=(0, 80, 60, 120))
    hb = axs[0].hexbin(m["y"], m["x"], cmap="Greys", mincnt=1, bins="log", linewidths=0.2, **kw)
    media_cancha(axs[0])
    axs[0].set_title("Los remates se concentran en el área")
    c = fig.colorbar(hb, ax=axs[0], shrink=0.7, pad=0.01); c.set_label("Remates (escala log)")
    hb2 = axs[1].hexbin(m["y"], m["x"], C=m["gol"], reduce_C_function=np.mean, cmap="viridis",
                        mincnt=20, vmin=0, vmax=0.5, linewidths=0.2, **kw)
    media_cancha(axs[1])
    axs[1].set_title("La conversión cae lejos del arco")
    c2 = fig.colorbar(hb2, ax=axs[1], shrink=0.7, pad=0.01); c2.set_label("Proporción de goles")
    fig.savefig(FIG / "mapa_remates.png"); plt.close(fig)


def fig_dist_ang(m):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    series = [("Pie", m[m["cabeza"] == 0], "#4c72b0"), ("Cabeza", m[m["cabeza"] == 1], "#dd8452")]
    for nombre, g, col in series:
        bins = np.arange(0, 42, 2)
        b = pd.cut(g["distancia"], bins)
        t = g.groupby(b, observed=True)["gol"].agg(["sum", "count"])
        t = t[t["count"] >= 30]
        xc = np.array([iv.mid for iv in t.index])
        lo, hi = ic_binomial(t["sum"].values, t["count"].values)
        axs[0].fill_between(xc, lo, hi, color=col, alpha=0.2, lw=0)
        axs[0].plot(xc, t["sum"] / t["count"], "o-", color=col, ms=3, lw=1.2)
        axs[0].text(*({"Pie": (9.5, 0.33), "Cabeza": (3.2, 0.03)}[nombre]), nombre, color=col, fontsize=8)
        bins_a = np.arange(0, 95, 5)
        a = pd.cut(np.degrees(g["angulo"]), bins_a)
        t = g.groupby(a, observed=True)["gol"].agg(["sum", "count"])
        t = t[t["count"] >= 30]
        xc = np.array([iv.mid for iv in t.index])
        lo, hi = ic_binomial(t["sum"].values, t["count"].values)
        axs[1].fill_between(xc, lo, hi, color=col, alpha=0.2, lw=0)
        axs[1].plot(xc, t["sum"] / t["count"], "o-", color=col, ms=3, lw=1.2)
    axs[0].set_xlabel("Distancia al centro del arco (m)"); axs[0].set_ylabel("Proporción de goles")
    axs[1].set_xlabel("Ángulo visible del arco (grados)")
    axs[0].set_title("Lejos del arco casi nada entra")
    axs[1].set_title("Más ángulo, más gol")
    for ax in axs:
        ax.margins(0.03)
    fig.text(0.01, -0.10, "Bins con ≥ 30 remates; bandas: IC 95 % de Clopper-Pearson. Remates sin penales, ligas 2015/16.",
             fontsize=7, color="#555555")
    fig.savefig(FIG / "gol_vs_distancia_angulo.png"); plt.close(fig)


def fig_competiciones(desc, todas):
    d = desc.copy()
    lo, hi = ic_binomial(d["goles_sin_penal"].values, d["remates_sin_penal"].values)
    d["lo"], d["hi"] = lo, hi
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    yy = np.arange(len(d))[::-1]
    col = np.where(d["grupo"] == "ligas", "#4c72b0", "#c44e52")
    ax.hlines(yy, d["lo"], d["hi"], color=col, lw=1.5)
    ax.scatter(d["tasa_gol"], yy, color=col, s=22, zorder=3, label="Goles / remates (IC 95 %)")
    ax.scatter(d["xg_statsbomb_medio"], yy, facecolor="white", edgecolor=col, s=22, zorder=4,
               label="xG medio de StatsBomb")
    ax.set_yticks(yy, [f"{c}  (n={n:,})".replace(",", ".") for c, n in zip(d["competicion"], d["remates_sin_penal"])])
    ax.set_xlabel("Proporción de goles por remate (sin penales)")
    ax.set_title("Entre 8 % y 11 % de los remates sin penal terminan en gol")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color="#555555", ms=5, label="Goles / remates (IC 95 %)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=5, label="xG medio de StatsBomb"),
         Line2D([], [], color="#4c72b0", lw=2, label="Ligas 2015/16"),
         Line2D([], [], color="#c44e52", lw=2, label="Mundiales")]
    ax.legend(handles=h, loc="lower right", fontsize=7)
    ax.margins(x=0.08)
    fig.savefig(FIG / "tasa_gol_por_competicion.png"); plt.close(fig)


def main():
    estilo()
    FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
    out = {}
    for nombre in ["ligas_1516", "mundiales"]:
        raw = pd.read_parquet(PROC / f"remates_{nombre}.parquet")
        f = construir_features(raw)
        f.to_parquet(PROC / f"features_{nombre}.parquet", index=False)
        out[nombre] = f
        print(nombre, f.shape, "modelables:", len(filtrar_modelables(f)))
    todas = pd.concat(out.values(), ignore_index=True)
    desc = descriptivos(todas)
    desc.to_csv(RES / "descriptivos.csv", index=False)
    print(desc[["competicion", "partidos", "remates_sin_penal", "tasa_gol", "xg_statsbomb_medio",
                "tasa_penal"]].to_string(index=False))
    m = filtrar_modelables(out["ligas_1516"])
    fig_mapa(m); fig_dist_ang(m); fig_competiciones(desc, todas)


if __name__ == "__main__":
    main()
