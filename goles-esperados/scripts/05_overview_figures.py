"""Overview figures for the README (English).

Reads the metric tables in results/ (versioned) and, for the shot map, the
per-shot files that the pipeline writes (data/processed/remates_*.parquet and
results/predicciones_*.parquet). Those contain StatsBomb data and are not
versioned: run the pipeline first (see README). Runs in a few seconds.

    python scripts/05_overview_figures.py

Outputs: figures/overview_*.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import FIG, PROC, RES, media_cancha

EN = {
    "Modelo nulo": "Base rate only",
    "Logística (dist + áng)": "Logistic: distance + angle",
    "Logística extendida": "Logistic: + event features",
    "Logística ext. + FF": "Logistic: + event + defenders",
    "GAM + FF": "GAM: + event + defenders",
    "Boosting": "LightGBM: + event features",
    "Boosting + FF": "LightGBM: + event + defenders",
    "StatsBomb": "StatsBomb (commercial)",
}
COMP = {
    "Test ligas 2015/16": "Club leagues 2015/16\n(unseen matches)",
    "Mundial 2018": "Men's World Cup 2018",
    "Mundial 2022": "Men's World Cup 2022",
    "Mundial Femenino 2019": "Women's World Cup 2019",
    "Mundial Femenino 2023": "Women's World Cup 2023",
}
COL = {
    "Logística (dist + áng)": "#9e9e9e",
    "Logística ext. + FF": "#2b7bba",
    "Boosting + FF": "#c0392b",
    "StatsBomb": "#222222",
}

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def panel_label(ax, s):
    ax.text(-0.1, 1.05, s, transform=ax.transAxes, fontsize=12, fontweight="bold")


# ---------------------------------------------------------------------------
# Figure 1: unseen shots on the pitch, coloured by predicted xG
# ---------------------------------------------------------------------------
def fig_shotmap():
    pred = pd.read_parquet(RES / "predicciones_boosting_ff.parquet")[["id", "gol", "xg"]]
    shots = pd.read_parquet(PROC / "remates_ligas_1516.parquet", columns=["id", "x", "y"])
    d = pred.merge(shots, on="id").sort_values("xg")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    media_cancha(ax, color="#bbbbbb")
    sc = ax.scatter(d.y, d.x, c=d.xg, s=5 + 50 * d.xg, cmap="viridis", vmin=0, vmax=0.6,
                    alpha=0.8, lw=0, zorder=2)
    ax.set_ylim(83, 123)  # attacking third
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.02, aspect=35)
    cb.set_label("predicted probability of scoring (xG)")
    ax.set_title(f"xG of {len(d):,} shots from unseen matches (best open model)")
    out = FIG / "overview_shotmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2: features vs algorithm (log-loss) and calibration vs StatsBomb
# ---------------------------------------------------------------------------
def fig_models():
    m = pd.read_csv(RES / "metricas_ligas.csv")
    order = ["Logística (dist + áng)", "Logística extendida", "Boosting", "Logística ext. + FF",
             "GAM + FF", "Boosting + FF", "StatsBomb"]
    m = m.set_index("modelo").loc[order].reset_index()
    rel = pd.read_csv(RES / "confiabilidad_ligas.csv")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.5})

    y = np.arange(len(m))[::-1]
    groups = {"Logística (dist + áng)": "#9e9e9e", "Logística extendida": "#7fa7cf", "Boosting": "#7fa7cf",
              "Logística ext. + FF": "#2b7bba", "GAM + FF": "#2b7bba", "Boosting + FF": "#2b7bba",
              "StatsBomb": "#222222"}
    for yi, (_, r) in zip(y, m.iterrows()):
        c = groups[r.modelo]
        a.plot([r.log_loss_ic_inf, r.log_loss_ic_sup], [yi, yi], color=c, lw=2, alpha=0.5)
        a.plot(r.log_loss, yi, "o", color=c, ms=7)
        a.text(r.log_loss_ic_sup + 0.0015, yi, f"{r.log_loss:.3f}", va="center", fontsize=8.5, color="#333")
    sb = m.loc[m.modelo == "StatsBomb", "log_loss"].iloc[0]
    a.axvline(sb, color="#222222", ls=":", lw=0.9)
    a.set_yticks(y)
    a.set_yticklabels([EN[s] for s in m.modelo])
    a.set_xlabel("log-loss on unseen matches (lower is better), 95% CI")
    a.set_title("Better features beat a fancier algorithm")
    a.set_xlim(0.235, 0.31)
    panel_label(a, "a")

    for mod in ["Logística (dist + áng)", "Boosting + FF", "StatsBomb"]:
        r = rel[rel.modelo == mod]
        b.errorbar(r.p, r.obs, yerr=[r.obs - r.lo, r.hi - r.obs], fmt="o-", ms=4, lw=1.2,
                   capsize=0, color=COL[mod], label=EN[mod], alpha=0.9)
    b.plot([0, 0.5], [0, 0.5], "k--", lw=0.8)
    b.set_xlim(0, 0.5)
    b.set_ylim(0, 0.5)
    b.set_aspect("equal")
    b.set_xlabel("predicted xG (bin average)")
    b.set_ylabel("observed goal rate")
    b.set_title("Calibrated on unseen matches")
    b.legend(loc="upper left", fontsize=8.5)
    panel_label(b, "b")

    fig.text(0.01, -0.06, "Training: 30,596 non-penalty shots from the big-five European leagues 2015/16 "
             "(StatsBomb Open Data). Test: 7,713 shots from 310 held-out matches. CIs by match bootstrap.\n"
             "Light blue: event features (body part, play pattern, assist type). "
             "Dark blue: + freeze-frame features (defenders in the shooting cone, goalkeeper position).",
             fontsize=7.5, color="#555")
    out = FIG / "overview_models.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3: transfer to World Cups (goals / xG)
# ---------------------------------------------------------------------------
def fig_world_cups():
    g = pd.read_csv(RES / "goles_sobre_xg.csv")
    comps = list(COMP)
    mods = ["StatsBomb", "Boosting + FF", "Logística ext. + FF", "Logística (dist + áng)"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for i, c in enumerate(comps):
        for j, mod in enumerate(mods):
            r = g[(g.competicion == c) & (g.modelo == mod)]
            if r.empty:
                continue
            yi = -i - 0.18 * j
            ax.plot([r.ic_inf.iloc[0], r.ic_sup.iloc[0]], [yi, yi], color=COL[mod], lw=2, alpha=0.55)
            ax.plot(r.goles_sobre_xg.iloc[0], yi, "o", color=COL[mod], ms=6,
                    label=EN[mod] if i == 0 else None)
    ax.axvline(1, color="#888", ls="--", lw=0.9)
    ax.set_yticks([-i - 0.27 for i in range(len(comps))])
    ax.set_yticklabels([COMP[c] for c in comps])
    ax.set_xlabel("goals / xG   (1 = right total number of goals), 95% CI")
    ax.set_title("Trained on club leagues, tested on World Cups:\nonly the distance-and-angle model drifts")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    out = FIG / "overview_world_cups.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for f in (fig_shotmap, fig_models, fig_world_cups):
        print("wrote", f().relative_to(FIG.parent))
