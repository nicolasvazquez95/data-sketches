"""Descarga los remates de los datos abiertos de StatsBomb.

Para cada partido de las competiciones elegidas baja el JSON de eventos,
extrae solo los remates (con su freeze frame y los atributos del pase previo)
y guarda ese extracto en data/raw/remates/<match_id>.json. El JSON completo
de eventos no se guarda (son varios GB). La descarga es reanudable: los
partidos ya extraídos se saltean.

Al final consolida todo en:
    data/processed/remates_ligas_1516.parquet
    data/processed/remates_mundiales.parquet
    data/processed/partidos.parquet

Uso:
    python scripts/01_descargar_remates.py [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# (competition_id, season_id, grupo, etiqueta)
COMPETICIONES = [
    (2, 27, "ligas", "Premier League 2015/16"),
    (11, 27, "ligas", "La Liga 2015/16"),
    (9, 27, "ligas", "Bundesliga 2015/16"),
    (12, 27, "ligas", "Serie A 2015/16"),
    (7, 27, "ligas", "Ligue 1 2015/16"),
    (43, 3, "mundiales", "Mundial 2018"),
    (43, 106, "mundiales", "Mundial 2022"),
    (72, 30, "mundiales", "Mundial Femenino 2019"),
    (72, 107, "mundiales", "Mundial Femenino 2023"),
]

SESSION = requests.Session()


def get_json(url: str, retries: int = 4):
    for i in range(retries):
        try:
            r = SESSION.get(url, timeout=60)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))


def _name(d, key):
    v = d.get(key)
    return v.get("name") if isinstance(v, dict) else None


def extraer_remates(events: list[dict], match_id: int) -> list[dict]:
    by_id = {e["id"]: e for e in events}
    out = []
    for e in events:
        if _name(e, "type") != "Shot":
            continue
        s = e.get("shot", {})
        kp = by_id.get(s.get("key_pass_id")) if s.get("key_pass_id") else None
        p = kp.get("pass", {}) if kp else {}
        out.append(
            {
                "match_id": match_id,
                "id": e["id"],
                "period": e.get("period"),
                "minute": e.get("minute"),
                "second": e.get("second"),
                "team": _name(e, "team"),
                "player": _name(e, "player"),
                "position": _name(e, "position"),
                "play_pattern": _name(e, "play_pattern"),
                "x": e["location"][0],
                "y": e["location"][1],
                "under_pressure": bool(e.get("under_pressure", False)),
                "statsbomb_xg": s.get("statsbomb_xg"),
                "outcome": _name(s, "outcome"),
                "body_part": _name(s, "body_part"),
                "shot_type": _name(s, "type"),
                "technique": _name(s, "technique"),
                "first_time": bool(s.get("first_time", False)),
                "one_on_one": bool(s.get("one_on_one", False)),
                "aerial_won": bool(s.get("aerial_won", False)),
                "open_goal": bool(s.get("open_goal", False)),
                "follows_dribble": bool(s.get("follows_dribble", False)),
                "deflected": bool(s.get("deflected", False)),
                "redirect": bool(s.get("redirect", False)),
                "end_location": s.get("end_location"),
                "freeze_frame": [
                    {
                        "x": f["location"][0],
                        "y": f["location"][1],
                        "teammate": f.get("teammate"),
                        "position": _name(f, "position"),
                    }
                    for f in s.get("freeze_frame", [])
                ],
                "kp_height": _name(p, "height") if kp else None,
                "kp_type": _name(p, "type") if kp else None,
                "kp_technique": _name(p, "technique") if kp else None,
                "kp_body_part": _name(p, "body_part") if kp else None,
                "kp_cross": bool(p.get("cross", False)) if kp else False,
                "kp_through_ball": bool(p.get("through_ball", False)) if kp else False,
                "kp_cut_back": bool(p.get("cut_back", False)) if kp else False,
                "kp_switch": bool(p.get("switch", False)) if kp else False,
                "kp_length": p.get("length") if kp else None,
            }
        )
    return out


def procesar_partido(match_id: int) -> int:
    dest = RAW / "remates" / f"{match_id}.json"
    if dest.exists():
        return -1
    events = get_json(f"{BASE}/events/{match_id}.json")
    shots = extraer_remates(events, match_id)
    del events
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(shots), encoding="utf-8")
    tmp.replace(dest)
    return len(shots)


def main(workers: int):
    (RAW / "remates").mkdir(parents=True, exist_ok=True)
    (RAW / "partidos").mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    partidos = []
    for comp, season, grupo, etiqueta in COMPETICIONES:
        f = RAW / "partidos" / f"{comp}_{season}.json"
        if not f.exists():
            f.write_text(json.dumps(get_json(f"{BASE}/matches/{comp}/{season}.json")), encoding="utf-8")
        for m in json.loads(f.read_text(encoding="utf-8")):
            partidos.append(
                {
                    "match_id": m["match_id"],
                    "competicion": etiqueta,
                    "grupo": grupo,
                    "match_date": m.get("match_date"),
                    "home_team": m["home_team"]["home_team_name"],
                    "away_team": m["away_team"]["away_team_name"],
                    "home_score": m.get("home_score"),
                    "away_score": m.get("away_score"),
                    "stage": (m.get("competition_stage") or {}).get("name"),
                }
            )
        print(f"{etiqueta}: {sum(p['competicion'] == etiqueta for p in partidos)} partidos", flush=True)

    ids = [p["match_id"] for p in partidos]
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(procesar_partido, i): i for i in ids}
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(ids):
                print(f"{done}/{len(ids)} partidos ({time.time() - t0:.0f} s)", flush=True)

    # Consolidación
    import pandas as pd

    dfp = pd.DataFrame(partidos)
    dfp.to_parquet(PROC / "partidos.parquet", index=False)
    rows = []
    for i in ids:
        rows.extend(json.loads((RAW / "remates" / f"{i}.json").read_text(encoding="utf-8")))
    df = pd.DataFrame(rows).merge(dfp[["match_id", "competicion", "grupo"]], on="match_id")
    df["freeze_frame"] = df["freeze_frame"].map(json.dumps)
    df["end_location"] = df["end_location"].map(json.dumps)
    for grupo, nombre in [("ligas", "remates_ligas_1516"), ("mundiales", "remates_mundiales")]:
        sub = df[df["grupo"] == grupo]
        sub.to_parquet(PROC / f"{nombre}.parquet", index=False)
        print(f"{nombre}: {len(sub)} remates, {sub['match_id'].nunique()} partidos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    main(ap.parse_args().workers)
