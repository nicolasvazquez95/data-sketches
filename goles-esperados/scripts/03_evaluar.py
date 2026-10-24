"""Evalúa los modelos sobre el test de las ligas 2015/16 (partidos no vistos).

Compara los seis modelos propios, el xG de StatsBomb y un modelo nulo (tasa de gol
de entrenamiento para todos los remates).

Salidas: results/metricas_ligas.csv, results/confiabilidad_ligas.csv, results/diferencias_pareadas_ligas.csv,
         results/indicador_mitades.csv,
         figures/calibracion_ligas.png, figures/roc_ligas.png, figures/xg_vs_goles_equipos.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from comun import FIG, RES, cargar_ligas, estilo, filtrar_modelables, particion
from metricas import (COLORES, MODELOS, bootstrap_partidos, cargar_predicciones, metricas,
                      tabla_confiabilidad)

ETIQUETAS = list(MODELOS.values())


def evaluar(pred, tasa_base, nombre_conjunto, B=500):
    filas = []
    for m in ETIQUETAS:
        filas.append(dict(modelo=m, **metricas(pred["gol"].values, pred[m].values, tasa_base)))
    tab = pd.DataFrame(filas)
    nulo = np.full(len(pred), tasa_base)
    y = pred["gol"].values
    from metricas import brier, log_loss
    tab = pd.concat([tab, pd.DataFrame([dict(modelo="Modelo nulo", n=len(y), goles=int(y.sum()),
                                             xg_total=float(nulo.sum()), goles_sobre_xg=float(y.sum() / nulo.sum()),
                                             log_loss=log_loss(y, nulo), brier=brier(y, nulo), bss=0.0,
                                             mejora_logloss=0.0, auc=0.5)])], ignore_index=True)
    ic = bootstrap_partidos(pred.reset_index(drop=True), ETIQUETAS, tasa_base, B=B)
    tab = tab.merge(ic, on="modelo", how="left")
    tab.insert(0, "conjunto", nombre_conjunto)
    return tab


def fig_calibracion(pred, archivo, titulo, modelos=("Logística (dist + áng)", "Logística ext. + FF",
                                                     "GAM + FF", "Boosting + FF", "StatsBomb"), nb=12):
    fig, axs = plt.subplots(1, len(modelos), figsize=(9.6, 2.6), sharex=True, sharey=True)
    filas = []
    for ax, m in zip(axs, modelos):
        d = tabla_confiabilidad(pred["gol"].values, pred[m].values, nb)
        d["modelo"] = m; filas.append(d.reset_index())
        ax.plot([0.004, 1], [0.004, 1], color="#bbbbbb", lw=0.8, ls="--", zorder=1)
        ax.errorbar(d["p"], d["obs"].clip(lower=0.004), yerr=[d["obs"] - d["lo"].clip(lower=0.004), d["hi"] - d["obs"]],
                    fmt="o", ms=3, color=COLORES[m], ecolor=COLORES[m], elinewidth=0.8, capsize=0, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.004, 1); ax.set_ylim(0.004, 1)
        ax.set_title(m, color=COLORES[m])
        ax.set_xticks([0.01, 0.1, 1], ["0,01", "0,1", "1"]); ax.set_yticks([0.01, 0.1, 1], ["0,01", "0,1", "1"])
    axs[0].set_ylabel("Proporción observada de goles")
    fig.supxlabel("xG medio predicho en el bin (escala log)", fontsize=9, y=-0.06)
    fig.suptitle(titulo, x=0.06, ha="left", fontsize=9, y=1.04)
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(FIG / archivo); plt.close(fig)
    return pd.concat(filas)


def fig_roc(pred, tab):
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.8, ls="--")
    for m in ETIQUETAS:
        fpr, tpr, _ = roc_curve(pred["gol"], pred[m])
        auc = tab.loc[tab["modelo"] == m, "auc"].iloc[0]
        ax.plot(fpr, tpr, color=COLORES[m], lw=1.6 if m in ("StatsBomb", "Boosting + FF") else 1.0,
                label=f"{m} ({auc:.3f})".replace("0.", "0,"))
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Las variables de contexto suben el AUC de 0,74 a 0,81")
    ax.legend(loc="lower right", fontsize=6.5, title="Modelo (AUC)", title_fontsize=7)
    fig.savefig(FIG / "roc_ligas.png"); plt.close(fig)


def indicador_mitades(df_all):
    """¿Qué predice mejor los goles de la segunda mitad de la temporada: goles, remates o xG
    de la primera mitad? Usa el xG de StatsBomb (disponible para todos los partidos)."""
    df = filtrar_modelables(df_all)  # goles y xG sin penales
    part = pd.read_parquet(Path(RES).parent / "data" / "processed" / "partidos.parquet")
    df = df.merge(part[["match_id", "match_date"]], on="match_id")
    # La tabla de partidos asigna orden temporal dentro de cada liga
    filas = []
    for comp, g in df[df["grupo"] == "ligas"].groupby("competicion"):
        fechas = g.drop_duplicates("match_id").sort_values("match_date")
        if fechas["match_id"].nunique() < 100:
            continue  # la Bundesliga tiene solo 34 partidos en los datos abiertos
        corte = fechas["match_date"].iloc[len(fechas) // 2]
        g = g.assign(mitad=np.where(g["match_date"] < corte, 1, 2))
        agg = g.groupby(["team", "mitad"]).agg(goles=("gol", "sum"), remates=("gol", "size"),
                                               xg=("statsbomb_xg", "sum")).unstack("mitad")
        pj = g.drop_duplicates(["match_id", "team"]).groupby(["team", "mitad"]).size().unstack("mitad")
        for t in agg.index:
            filas.append(dict(competicion=comp, team=t,
                              goles_1=agg.loc[t, ("goles", 1)] / pj.loc[t, 1], remates_1=agg.loc[t, ("remates", 1)] / pj.loc[t, 1],
                              xg_1=agg.loc[t, ("xg", 1)] / pj.loc[t, 1], goles_2=agg.loc[t, ("goles", 2)] / pj.loc[t, 2]))
    return pd.DataFrame(filas)


def fig_equipos(pred, mit):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axs[0]
    m = "Boosting + FF"
    eq = pred.groupby(["competicion", "team"]).agg(goles=("gol", "sum"), xg=(m, "sum"), xg_sb=("StatsBomb", "sum"))
    lim = [0, eq[["goles", "xg"]].max().max() * 1.05]
    ax.plot(lim, lim, color="#bbbbbb", lw=0.8, ls="--")
    ax.scatter(eq["xg"], eq["goles"], s=10, color=COLORES[m], alpha=0.7, lw=0)
    r = np.corrcoef(eq["xg"], eq["goles"])[0, 1]
    ax.text(0.04, 0.93, f"r = {r:.2f}  ({len(eq)} equipos)".replace(".", ",", 1), transform=ax.transAxes, fontsize=8)
    ax.set_xlabel(f"xG en partidos de test ({m})"); ax.set_ylabel("Goles sin penal en partidos de test")
    ax.set_title("El xG agregado sigue a los goles por equipo")
    ax = axs[1]
    rng = np.random.default_rng(0)
    vals = []
    for c, lab in [("goles_1", "Goles"), ("remates_1", "Remates"), ("xg_1", "xG (StatsBomb)")]:
        r = np.corrcoef(mit[c], mit["goles_2"])[0, 1]
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(mit), len(mit))
            bs.append(np.corrcoef(mit[c].values[i], mit["goles_2"].values[i])[0, 1])
        vals.append((lab, r, *np.percentile(bs, [2.5, 97.5])))
    yy = np.arange(len(vals))[::-1]
    for (lab, r, lo, hi), yv in zip(vals, yy):
        col = "#222222" if lab.startswith("xG") else "#888888"
        ax.hlines(yv, lo, hi, color=col, lw=1.5); ax.plot(r, yv, "o", color=col, ms=5)
        ax.text(hi + 0.01, yv, f"{r:.2f}".replace(".", ","), va="center", fontsize=7.5, color=col)
    ax.set_yticks(yy, [v[0] for v in vals]); ax.set_xlim(0.3, 1); ax.set_ylim(-0.6, len(vals) - 0.4)
    ax.set_xlabel("Correlación con goles/partido en la 2.ª mitad")
    ax.set_title("El xG anticipa la 2.ª mitad algo mejor")
    fig.text(0.55, -0.06, f"Por partido, primera mitad de cada temporada; {len(mit)} equipos de 4 ligas; IC 95 % bootstrap.",
             fontsize=7, color="#555555")
    fig.subplots_adjust(wspace=0.45)
    fig.savefig(FIG / "xg_vs_goles_equipos.png"); plt.close(fig)
    return pd.DataFrame(vals, columns=["predictor", "r", "ic_inf", "ic_sup"])


PARES = [("Logística extendida", "Logística (dist + áng)"), ("Logística ext. + FF", "Logística extendida"),
         ("Boosting", "Logística extendida"), ("Boosting + FF", "Logística ext. + FF"),
         ("GAM + FF", "Logística ext. + FF"), ("Boosting + FF", "Boosting"), ("Boosting + FF", "StatsBomb"),
         ("Logística ext. + FF", "StatsBomb")]


def diferencias_pareadas(pred, B=1000, seed=2):
    """Diferencia de log-loss (A - B) con IC 95 % por bootstrap pareado de partidos."""
    from metricas import EPS
    y = pred["gol"].values
    ll = {m: -(y * np.log(np.clip(pred[m].values, EPS, 1)) + (1 - y) * np.log(np.clip(1 - pred[m].values, EPS, 1)))
          for m in ETIQUETAS}
    g = pd.DataFrame({m: ll[m] for m in ETIQUETAS}).assign(match_id=pred["match_id"].values)
    s = g.groupby("match_id").agg(["sum"]); s.columns = [c[0] for c in s.columns]
    n = g.groupby("match_id").size().values
    rng = np.random.default_rng(seed)
    filas = []
    idx = [rng.integers(0, len(s), len(s)) for _ in range(B)]
    for a, b in PARES:
        da = s[a].values - s[b].values
        obs = da.sum() / n.sum()
        bs = [da[i].sum() / n[i].sum() for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        filas.append(dict(modelo_a=a, modelo_b=b, dif_logloss=obs, ic_inf=lo, ic_sup=hi,
                          a_mejor=bool(hi < 0), b_mejor=bool(lo > 0)))
    return pd.DataFrame(filas)


def main():
    estilo()
    df = filtrar_modelables(cargar_ligas())
    test = particion(df)
    tasa = float(df.loc[~test, "gol"].mean())
    print("tasa base (entrenamiento):", round(tasa, 4), "| remates test:", int(test.sum()),
          "| partidos test:", df.loc[test, "match_id"].nunique())
    pred = cargar_predicciones(RES)
    tab = evaluar(pred, tasa, "test_ligas")
    tab.to_csv(RES / "metricas_ligas.csv", index=False)
    cols = ["modelo", "log_loss", "brier", "bss", "auc", "ece", "cal_intercepto", "cal_pendiente", "goles_sobre_xg"]
    print(tab[cols].round(4).to_string(index=False))
    dif = diferencias_pareadas(pred)
    dif.to_csv(RES / "diferencias_pareadas_ligas.csv", index=False)
    print(dif.round(5).to_string(index=False))
    conf = fig_calibracion(pred, "calibracion_ligas.png",
                           "En partidos no vistos de las ligas 2015/16 todos los modelos siguen la diagonal (bins por cuantiles, IC 95 %)")
    conf.to_csv(RES / "confiabilidad_ligas.csv", index=False)
    fig_roc(pred, tab)
    mit = indicador_mitades(cargar_ligas())
    r = fig_equipos(pred, mit)
    r.to_csv(RES / "indicador_mitades.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
