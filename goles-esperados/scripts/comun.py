"""Utilidades comunes: rutas, geometría del remate, features, partición y estilo de figuras."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
RES = ROOT / "results"

YD = 0.9144  # metros por yarda (StatsBomb usa una cancha de 120 x 80 yardas)
GOAL_X, GOAL_Y, GOAL_W = 120.0, 40.0, 8.0  # arco rival: x = 120, y entre 36 y 44
SEED = 20151516

# ---------------------------------------------------------------- geometría


def distancia_angulo(x, y):
    """Distancia (m) al centro del arco y ángulo (rad) subtendido por los postes."""
    dx = GOAL_X - np.asarray(x, float)
    dy = np.asarray(y, float) - GOAL_Y
    dist = np.hypot(dx, dy) * YD
    ang = np.arctan2(GOAL_W * dx, dx**2 + dy**2 - (GOAL_W / 2) ** 2)
    ang = np.where(ang < 0, ang + np.pi, ang)
    return dist, ang


def _en_triangulo(px, py, ax, ay, bx, by, cx, cy):
    d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by)
    d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy)
    d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def features_freeze_frame(x, y, ff_json):
    """Variables derivadas del freeze frame de un remate."""
    ff = json.loads(ff_json)
    out = dict(ff_disponible=len(ff) > 0, n_def_cono=np.nan, n_rivales_3m=np.nan,
               dist_rival_cercano=np.nan, arquero_dist_arco=np.nan,
               arquero_en_cono=np.nan, arquero_dist_remate=np.nan)
    if not ff:
        return out
    rivales = [f for f in ff if not f["teammate"]]
    arq = [f for f in rivales if f["position"] == "Goalkeeper"]
    campo = [f for f in rivales if f["position"] != "Goalkeeper"]
    tri = (x, y, GOAL_X, GOAL_Y - GOAL_W / 2, GOAL_X, GOAL_Y + GOAL_W / 2)
    if campo:
        px = np.array([f["x"] for f in campo]); py = np.array([f["y"] for f in campo])
        d = np.hypot(px - x, py - y) * YD
        out["n_def_cono"] = int(_en_triangulo(px, py, *tri).sum())
        out["n_rivales_3m"] = int((d < 3).sum())
        out["dist_rival_cercano"] = float(d.min())
    else:
        out["n_def_cono"] = 0; out["n_rivales_3m"] = 0
    if arq:
        g = arq[0]
        out["arquero_dist_arco"] = float(np.hypot(GOAL_X - g["x"], GOAL_Y - g["y"]) * YD)
        out["arquero_dist_remate"] = float(np.hypot(g["x"] - x, g["y"] - y) * YD)
        out["arquero_en_cono"] = float(_en_triangulo(np.array([g["x"]]), np.array([g["y"]]), *tri)[0])
    return out


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables explicativas a un DataFrame de remates crudos."""
    df = df.copy()
    # Los datos abiertos usan dos nombres para dos equipos de la Ligue 1 2015/16
    df["team"] = df["team"].replace({"Marseille": "Olympique de Marseille", "Caen": "Stade Malherbe Caen"})
    df["gol"] = (df["outcome"] == "Goal").astype(int)
    df["distancia"], df["angulo"] = distancia_angulo(df["x"], df["y"])
    df["log_distancia"] = np.log(df["distancia"].clip(lower=0.5))
    df["cabeza"] = (df["body_part"] == "Head").astype(int)
    df["otra_parte"] = (df["body_part"] == "Other").astype(int)
    df["tiro_libre_directo"] = (df["shot_type"] == "Free Kick").astype(int)
    patron = {"Regular Play": "juego", "From Counter": "contraataque", "From Corner": "corner",
              "From Free Kick": "tiro_libre", "From Throw In": "lateral", "From Goal Kick": "juego",
              "From Keeper": "juego", "From Kick Off": "juego", "Other": "juego"}
    df["patron"] = df["play_pattern"].map(patron).fillna("juego")
    tec = {"Normal": "normal", "Half Volley": "media_volea", "Volley": "volea", "Lob": "globo",
           "Overhead Kick": "chilena", "Backheel": "taco", "Diving Header": "palomita"}
    df["tecnica"] = df["technique"].map(tec).fillna("normal")
    for c in ["first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won",
              "under_pressure", "kp_cross", "kp_through_ball", "kp_cut_back"]:
        df[c] = df[c].astype(int)
    df["asistido"] = df["kp_height"].notna().astype(int)
    df["pase_alto"] = (df["kp_height"] == "High Pass").astype(int)
    ffv = [features_freeze_frame(x, y, f) for x, y, f in zip(df["x"], df["y"], df["freeze_frame"])]
    ffd = pd.DataFrame(ffv, index=df.index)
    ffd["ff_disponible"] = ffd["ff_disponible"].astype(int)
    return pd.concat([df, ffd], axis=1)


def filtrar_modelables(df: pd.DataFrame) -> pd.DataFrame:
    """Remates que entran a los modelos: sin penales, sin tandas (period 5) ni tipos marginales."""
    return df[(df["period"] < 5) & df["shot_type"].isin(["Open Play", "Free Kick"])].copy()


# Conjuntos de variables por modelo
VARS_BASE = ["distancia", "angulo"]
VARS_EXT_NUM = ["log_distancia", "distancia", "angulo", "cabeza", "otra_parte", "tiro_libre_directo",
                "first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won",
                "under_pressure", "asistido", "pase_alto", "kp_cross", "kp_through_ball", "kp_cut_back"]
VARS_EXT_CAT = ["patron", "tecnica"]
VARS_FF = ["n_def_cono", "n_rivales_3m", "dist_rival_cercano", "arquero_dist_arco",
           "arquero_en_cono", "arquero_dist_remate"]
# Nota: todos los remates sin penal tienen freeze frame (solo faltan en 363 penales), por eso
# ff_disponible no entra a los modelos.


CATEGORIAS = {
    "patron": ["juego", "contraataque", "corner", "tiro_libre", "lateral"],
    "tecnica": ["normal", "media_volea", "volea", "globo", "chilena", "taco", "palomita"],
}


def matriz_diseno(df: pd.DataFrame, num: list[str], cat: list[str], medianas: dict | None = None):
    """Matriz numérica para modelos lineales: dummies con categorías fijas (la primera es la
    referencia) e imputación por mediana de entrenamiento + indicadoras de faltante."""
    X = df[num].astype(float).copy()
    if medianas is None:
        medianas = {c: float(X[c].median()) for c in num if X[c].isna().any()}
    for c, med in medianas.items():
        if c in X:
            if c.startswith("arquero_"):
                X["sin_arquero"] = df["arquero_dist_arco"].isna().astype(float)
            X[c] = X[c].fillna(med)
    for c in cat:
        for nivel in CATEGORIAS[c][1:]:
            X[f"{c}_{nivel}"] = (df[c] == nivel).astype(float)
    return X, medianas


def cargar_ligas() -> pd.DataFrame:
    return pd.read_parquet(PROC / "features_ligas_1516.parquet")


def cargar_mundiales() -> pd.DataFrame:
    return pd.read_parquet(PROC / "features_mundiales.parquet")


def particion(df: pd.DataFrame, frac_test: float = 0.2) -> pd.Series:
    """True = test. Partición por partido, estratificada por competición, con semilla fija."""
    rng = np.random.default_rng(SEED)
    test_ids = []
    for _, g in df.groupby("competicion"):
        ids = np.sort(g["match_id"].unique())
        n = int(round(frac_test * len(ids)))
        test_ids.extend(rng.choice(ids, size=n, replace=False))
    return df["match_id"].isin(set(test_ids))


def guardar_predicciones(nombre: str, df: pd.DataFrame, p_test, p_mund):
    """Guarda las predicciones de test (ligas) y Mundiales con columnas comunes."""
    RES.mkdir(exist_ok=True)
    cols = ["id", "match_id", "competicion", "team", "gol", "statsbomb_xg"]
    a = df[cols].copy(); a["xg"] = p_test; a["conjunto"] = "test_ligas"
    a.to_parquet(RES / f"predicciones_{nombre}.parquet", index=False)
    if p_mund is not None:
        m = p_mund[0][cols].copy(); m["xg"] = p_mund[1]; m["conjunto"] = "mundiales"
        m.to_parquet(RES / f"predicciones_{nombre}_mundiales.parquet", index=False)


# ---------------------------------------------------------------- figuras

PALETA = {"Logística (dist + áng)": "#9e9e9e", "Logística extendida": "#4c72b0",
          "GAM (splines)": "#55a868", "Gradient boosting": "#c44e52", "StatsBomb": "#222222"}


def estilo():
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.titlelocation": "left", "figure.dpi": 100,
    })


def media_cancha(ax, color="#888888", lw=0.8):
    """Dibuja la mitad ofensiva de una cancha StatsBomb (x de 60 a 120), vista con el arco arriba."""
    def L(xs, ys):
        ax.plot(ys, xs, color=color, lw=lw, zorder=3)
    L([60, 120, 120, 60, 60], [0, 0, 80, 80, 0])  # borde
    L([120, 102, 102, 120], [18, 18, 62, 62])  # área grande
    L([120, 114, 114, 120], [30, 30, 50, 50])  # área chica
    L([120, 122, 122, 120], [36, 36, 44, 44])  # arco
    t = np.linspace(0, np.pi, 100)
    ax.plot(40 + 10 * np.cos(t), 60 + 10 * np.sin(t), color=color, lw=lw, zorder=3)
    tt = np.linspace(np.arcsin(6 / 10), np.pi - np.arcsin(6 / 10), 50)
    ax.plot(40 + 10 * np.cos(tt), 108 - 10 * np.sin(tt), color=color, lw=lw, zorder=3)
    ax.scatter([40], [108], s=4, color=color, zorder=3)
    ax.set_xlim(-1, 81); ax.set_ylim(59, 123)
    ax.set_aspect("equal"); ax.axis("off")
