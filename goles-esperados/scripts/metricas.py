"""Métricas de evaluación de modelos xG y utilidades de bootstrap por partido."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

EPS = 1e-6

MODELOS = {  # archivo de predicciones -> etiqueta
    "logistica_dist_angulo": "Logística (dist + áng)",
    "logistica_extendida": "Logística extendida",
    "logistica_extendida_ff": "Logística ext. + FF",
    "gam": "GAM + FF",
    "boosting": "Boosting",
    "boosting_ff": "Boosting + FF",
    "statsbomb": "StatsBomb",
}
COLORES = {
    "Logística (dist + áng)": "#9e9e9e", "Logística extendida": "#9ecae1", "Logística ext. + FF": "#2171b5",
    "GAM + FF": "#41ab5d", "Boosting": "#fcae91", "Boosting + FF": "#cb181d", "StatsBomb": "#222222",
    "Modelo nulo": "#bbbbbb",
}


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, n_bins=10):
    """Error de calibración esperado con bins por cuantiles de la probabilidad predicha."""
    q = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float(np.sum(d["n"] / d["n"].sum() * np.abs(d["y"] - d["p"])))


def calibracion_lineal(y, p):
    """Intercepto y pendiente de la recalibración logística y ~ a + b * logit(p) (ideal: 0 y 1)."""
    X = sm.add_constant(logit(p))
    f = sm.Logit(y, X).fit(disp=0)
    return float(f.params[0]), float(f.params[1])


def metricas(y, p, tasa_base):
    y = np.asarray(y); p = np.asarray(p)
    ll0 = log_loss(y, np.full_like(p, tasa_base, dtype=float))
    b0 = brier(y, np.full_like(p, tasa_base, dtype=float))
    a, b = calibracion_lineal(y, p)
    return dict(
        n=len(y), goles=int(y.sum()), xg_total=float(p.sum()), goles_sobre_xg=float(y.sum() / p.sum()),
        log_loss=log_loss(y, p), brier=brier(y, p), bss=1 - brier(y, p) / b0, mejora_logloss=1 - log_loss(y, p) / ll0,
        auc=float(roc_auc_score(y, p)), ece=ece(y, p), cal_intercepto=a, cal_pendiente=b,
    )


def bootstrap_partidos(df, cols_pred, tasa_base, B=500, seed=0, funcs=("log_loss", "brier", "auc", "ece")):
    """IC 95 % por bootstrap de partidos (remuestreo de match_id con reemplazo)."""
    rng = np.random.default_rng(seed)
    grupos = {m: g.index.values for m, g in df.groupby("match_id")}
    ids = np.array(list(grupos))
    y_all = df["gol"].values
    f = {"log_loss": log_loss, "brier": brier, "auc": lambda y, p: roc_auc_score(y, p), "ece": ece}
    res = {c: {k: [] for k in funcs} for c in cols_pred}
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for _ in range(B):
        s = rng.choice(ids, size=len(ids), replace=True)
        idx = pos.loc[np.concatenate([grupos[i] for i in s])].values
        y = y_all[idx]
        for c in cols_pred:
            p = df[c].values[idx]
            for k in funcs:
                res[c][k].append(f[k](y, p))
    out = []
    for c in cols_pred:
        row = {"modelo": c}
        for k in funcs:
            row[f"{k}_ic_inf"], row[f"{k}_ic_sup"] = np.percentile(res[c][k], [2.5, 97.5])
        out.append(row)
    return pd.DataFrame(out)


def tabla_confiabilidad(y, p, n_bins=12):
    q = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "b": q}).groupby("b").agg(k=("y", "sum"), n=("y", "size"), p=("p", "mean"))
    d["obs"] = d["k"] / d["n"]
    d["lo"] = np.where(d["k"] > 0, beta.ppf(0.025, d["k"], d["n"] - d["k"] + 1), 0)
    d["hi"] = np.where(d["k"] < d["n"], beta.ppf(0.975, d["k"] + 1, d["n"] - d["k"]), 1)
    return d


def cargar_predicciones(res_dir, sufijo=""):
    """Une las predicciones de todos los modelos en un DataFrame ancho (una columna por modelo)."""
    base = None
    for archivo, etiqueta in MODELOS.items():
        if archivo == "statsbomb":
            continue
        d = pd.read_parquet(res_dir / f"predicciones_{archivo}{sufijo}.parquet")
        if base is None:
            base = d.drop(columns=["xg"]).copy()
            base["StatsBomb"] = base["statsbomb_xg"]
        assert (d["id"].values == base["id"].values).all(), f"orden distinto en {archivo}"
        base[etiqueta] = d["xg"].values
    return base
