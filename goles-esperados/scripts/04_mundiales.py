"""Contraste con los Mundiales: ¿se transfieren los modelos entrenados en las ligas?

Aplica sin reentrenar los modelos ajustados con los partidos de entrenamiento de las
ligas 2015/16 a los Mundiales masculinos 2018 y 2022 y femeninos 2019 y 2023.
Mide la descalibración (goles / xG, intercepto y pendiente de calibración) y evalúa
dos recalibraciones simples con validación cruzada por partido dentro de cada torneo:
  * intercepto: logit(p') = a + logit(p)        (corrige el nivel)
  * Platt:      logit(p') = a + b * logit(p)    (corrige nivel y pendiente)

Salidas: results/metricas_mundiales.csv, results/recalibracion_mundiales.csv,
         results/goles_sobre_xg.csv,
         figures/calibracion_mundiales.png, figures/goles_sobre_xg_competicion.png,
         figures/xg_vs_goles_selecciones.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

from comun import FIG, RES, cargar_ligas, estilo, filtrar_modelables, particion
from metricas import (COLORES, MODELOS, bootstrap_partidos, cargar_predicciones, log_loss, logit, metricas,
                      tabla_confiabilidad)

ETIQUETAS = list(MODELOS.values())
FOCO = ["Logística (dist + áng)", "Logística ext. + FF", "Boosting + FF", "StatsBomb"]
ORDEN = ["Test ligas 2015/16", "Mundial 2018", "Mundial 2022", "Mundial Femenino 2019", "Mundial Femenino 2023"]


def ratio_bootstrap(d, cols, B=1000, seed=1):
    rng = np.random.default_rng(seed)
    g = d.groupby("match_id").agg(gol=("gol", "sum"), **{c: (c, "sum") for c in cols})
    out = {}
    for c in cols:
        bs = []
        for _ in range(B):
            s = g.iloc[rng.integers(0, len(g), len(g))]
            bs.append(s["gol"].sum() / s[c].sum())
        out[c] = (g["gol"].sum() / g[c].sum(), *np.percentile(bs, [2.5, 97.5]))
    return out


def recalibrar(d, col):
    """Log-loss antes y después de recalibrar, con CV de 5 particiones por partido."""
    y, z = d["gol"].values, logit(d[col].values)
    p_int, p_platt = np.zeros(len(d)), np.zeros(len(d))
    for itr, iva in GroupKFold(n_splits=5).split(z, y, d["match_id"].values):
        f1 = sm.GLM(y[itr], np.ones((len(itr), 1)), family=sm.families.Binomial(), offset=z[itr]).fit()
        p_int[iva] = 1 / (1 + np.exp(-(f1.params[0] + z[iva])))
        f2 = sm.Logit(y[itr], sm.add_constant(z[itr])).fit(disp=0)
        p_platt[iva] = 1 / (1 + np.exp(-(f2.params[0] + f2.params[1] * z[iva])))
    return log_loss(y, d[col].values), log_loss(y, p_int), log_loss(y, p_platt)


def main():
    estilo()
    lig = filtrar_modelables(cargar_ligas())
    tasa = float(lig.loc[~particion(lig), "gol"].mean())
    test = cargar_predicciones(RES)
    test["competicion"] = "Test ligas 2015/16"
    mund = cargar_predicciones(RES, "_mundiales")

    # --- métricas por torneo
    filas, ic = [], []
    for comp in ORDEN[1:]:
        d = mund[mund["competicion"] == comp].reset_index(drop=True)
        for m in ETIQUETAS:
            filas.append(dict(competicion=comp, modelo=m, **metricas(d["gol"].values, d[m].values, tasa)))
        b = bootstrap_partidos(d, ETIQUETAS, tasa, B=300)
        b["competicion"] = comp; ic.append(b)
    tab = pd.DataFrame(filas).merge(pd.concat(ic), on=["competicion", "modelo"])
    tab.to_csv(RES / "metricas_mundiales.csv", index=False)
    print(tab[["competicion", "modelo", "log_loss", "brier", "auc", "ece", "cal_intercepto", "cal_pendiente",
               "goles_sobre_xg"]].round(3).to_string(index=False))

    # --- goles / xG por competición
    filas = []
    todas = pd.concat([test, mund], ignore_index=True)
    for comp in ORDEN:
        d = todas[todas["competicion"] == comp]
        for m, (r, lo, hi) in ratio_bootstrap(d, FOCO).items():
            filas.append(dict(competicion=comp, modelo=m, goles_sobre_xg=r, ic_inf=lo, ic_sup=hi,
                              goles=int(d["gol"].sum()), xg=float(d[m].sum()), remates=len(d)))
    rat = pd.DataFrame(filas); rat.to_csv(RES / "goles_sobre_xg.csv", index=False)

    # --- contexto de los remates por competición (¿por qué se descalibra la logística simple?)
    lig_te = lig[particion(lig)].assign(competicion="Test ligas 2015/16")
    from comun import cargar_mundiales
    mu = filtrar_modelables(cargar_mundiales())
    ctx = pd.concat([lig_te, mu]).groupby("competicion").agg(
        remates=("gol", "size"), tasa_gol=("gol", "mean"), distancia_media=("distancia", "mean"),
        angulo_medio_grados=("angulo", lambda a: np.degrees(a).mean()), pct_cabeza=("cabeza", "mean"),
        defensores_en_cono=("n_def_cono", "mean"), rivales_a_3m=("n_rivales_3m", "mean"),
        dist_rival_cercano=("dist_rival_cercano", "mean"), arquero_en_cono=("arquero_en_cono", "mean"),
        pct_bajo_presion=("under_pressure", "mean")).reindex(ORDEN)
    xgm = todas.groupby("competicion")[FOCO].mean().add_prefix("xg_medio_")
    ctx = ctx.join(xgm)
    ctx.to_csv(RES / "contexto_competiciones.csv")
    print(ctx.round(3).T.to_string())

    # --- recalibración
    filas = []
    for comp in ORDEN[1:]:
        d = mund[mund["competicion"] == comp].reset_index(drop=True)
        for m in FOCO:
            ll, ll_i, ll_p = recalibrar(d, m)
            filas.append(dict(competicion=comp, modelo=m, logloss_original=ll, logloss_intercepto=ll_i,
                              logloss_platt=ll_p))
    rec = pd.DataFrame(filas); rec.to_csv(RES / "recalibracion_mundiales.csv", index=False)
    print(rec.round(4).to_string(index=False))

    # --- figura: goles / xG
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    off = dict(zip(FOCO, np.linspace(-0.27, 0.27, len(FOCO))))
    yy = {c: i for i, c in enumerate(ORDEN[::-1])}
    ax.axvline(1, color="#bbbbbb", lw=0.8, ls="--")
    for _, r in rat.iterrows():
        y = yy[r["competicion"]] + off[r["modelo"]]
        ax.hlines(y, r["ic_inf"], r["ic_sup"], color=COLORES[r["modelo"]], lw=1.2)
        ax.plot(r["goles_sobre_xg"], y, "o", ms=4, color=COLORES[r["modelo"]],
                label=r["modelo"] if r["competicion"] == ORDEN[0] else None)
    ax.set_yticks(list(yy.values()), list(yy.keys()))
    ax.set_xlabel("Goles / xG (1 = calibrado en el total)")
    ax.set_title("Solo la logística simple se aparta de goles = xG en los Mundiales")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
    fig.text(0.0, -0.05, "Remates sin penal; IC 95 % por bootstrap de partidos. Modelos entrenados en ligas 2015/16.",
             fontsize=7, color="#555555")
    fig.savefig(FIG / "goles_sobre_xg_competicion.png"); plt.close(fig)

    # --- figura: calibración por grupo de torneos
    grupos = {"Masculinos 2018 + 2022": ["Mundial 2018", "Mundial 2022"],
              "Femeninos 2019 + 2023": ["Mundial Femenino 2019", "Mundial Femenino 2023"]}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), sharex=True, sharey=True)
    for ax, (tit, comps) in zip(axs, grupos.items()):
        d = mund[mund["competicion"].isin(comps)]
        ax.plot([0.004, 1], [0.004, 1], color="#bbbbbb", lw=0.8, ls="--")
        for j, m in enumerate(["Logística (dist + áng)", "Boosting + FF", "StatsBomb"]):
            t = tabla_confiabilidad(d["gol"].values, d[m].values, 8)
            sh = 1 + (j - 1) * 0.04
            ax.errorbar(t["p"] * sh, t["obs"].clip(lower=0.004),
                        yerr=[t["obs"] - t["lo"].clip(lower=0.004), t["hi"] - t["obs"]], fmt="o-", ms=3, lw=0.8,
                        color=COLORES[m], elinewidth=0.7, label=m)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.004, 1); ax.set_ylim(0.004, 1)
        ax.set_xticks([0.01, 0.1, 1], ["0,01", "0,1", "1"]); ax.set_yticks([0.01, 0.1, 1], ["0,01", "0,1", "1"])
        ax.set_title(f"{tit} (n = {len(d):,})".replace(",", "."))
        ax.set_xlabel("xG medio predicho en el bin")
    axs[0].set_ylabel("Proporción observada de goles")
    axs[0].legend(loc="upper left", fontsize=7)
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle("En los Mundiales los modelos siguen calibrados por bins (IC 95 %)", x=0.06, ha="left",
                 fontsize=9, y=1.03)
    fig.savefig(FIG / "calibracion_mundiales.png"); plt.close(fig)

    # --- figura: xG vs goles por selección y torneo
    m = "Boosting + FF"
    eq = mund.groupby(["competicion", "team"]).agg(goles=("gol", "sum"), xg=(m, "sum"), pj=("match_id", "nunique"))
    eq = eq.reset_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    lim = [0, eq[["goles", "xg"]].max().max() * 1.05]
    ax.plot(lim, lim, color="#bbbbbb", lw=0.8, ls="--")
    cols = {"Mundial 2018": "#c44e52", "Mundial 2022": "#8c1d22", "Mundial Femenino 2019": "#6a51a3",
            "Mundial Femenino 2023": "#9e9ac8"}
    for comp, g in eq.groupby("competicion"):
        ax.scatter(g["xg"], g["goles"], s=12, color=cols[comp], label=comp, alpha=0.85, lw=0)
    r = np.corrcoef(eq["xg"], eq["goles"])[0, 1]
    ax.text(0.04, 0.80, f"r = {r:.2f}\n{len(eq)} selecciones-torneo".replace(".", ",", 1), transform=ax.transAxes,
            fontsize=7.5, va="top")
    lab = eq.assign(res=eq["goles"] - eq["xg"]).sort_values("res")
    for _, rr in pd.concat([lab.head(2), lab.tail(2)]).iterrows():
        der = rr["goles"] > 0.7 * lim[1]
        ax.annotate(f"{rr['team']} {rr['competicion'][-4:]}", (rr["xg"], rr["goles"]), fontsize=6.5,
                    xytext=(-5 if der else 4, -3 if rr["goles"] < rr["xg"] else 3), textcoords="offset points",
                    ha="right" if der else "left")
    ax.set_xlabel(f"xG sin penales ({m})"); ax.set_ylabel("Goles sin penal")
    ax.set_title("El xG del torneo ordena a las selecciones")
    ax.legend(loc="lower right", fontsize=6.5)
    fig.savefig(FIG / "xg_vs_goles_selecciones.png"); plt.close(fig)
    eq.to_csv(RES / "xg_vs_goles_selecciones.csv", index=False)


if __name__ == "__main__":
    main()
