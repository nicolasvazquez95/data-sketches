# goles-esperados

Modelos de goles esperados (xG): revisión bibliográfica, implementación de
varios modelos en Python sobre los datos abiertos de StatsBomb y evaluación de
qué tan bien se ajustan, dentro de las ligas y al transferirlos a los Mundiales.

## Descripción

Un modelo xG estima la probabilidad de que un remate termine en gol a partir de
sus circunstancias (posición, parte del cuerpo, tipo de jugada, ubicación de
defensores y arquero). El proyecto responde cuatro preguntas:

1. ¿Cuánto explican la distancia y el ángulo solos?
2. ¿Qué aporta más, un modelo más flexible o mejores variables?
3. ¿Están bien calibrados los modelos en partidos no vistos?
4. ¿Se transfieren los modelos entrenados en ligas de clubes a los Mundiales,
   masculinos y femeninos?

El marco teórico está en [`theory/revision-bibliografica.md`](theory/revision-bibliografica.md)
y los resultados en [`summary.md`](summary.md).

## Estructura

```
goles-esperados/
├── README.md
├── summary.md                  # resumen global de resultados
├── environment.yml             # entorno conda "xg"
├── theory/
│   └── revision-bibliografica.md
├── scripts/                    # pipeline que no es un algoritmo de xG
│   ├── comun.py                # rutas, geometría, features, partición, estilo
│   ├── metricas.py             # log-loss, Brier, AUC, ECE, calibración, bootstrap
│   ├── 01_descargar_remates.py
│   ├── 02_features.py          # variables + análisis exploratorio
│   ├── 03_evaluar.py           # evaluación en el test de las ligas
│   └── 04_mundiales.py         # transferencia a los Mundiales
├── models/                     # un script por algoritmo
│   ├── 01_logistica_dist_angulo.py
│   ├── 02_logistica_extendida.py   # con y sin freeze frame
│   ├── 03_gam.py                   # splines + producto tensorial dist x áng
│   └── 04_gradient_boosting.py     # LightGBM, con y sin freeze frame
├── data/
│   ├── raw/                    # extractos por partido (no versionado)
│   └── processed/              # remates (versionados) y features (regenerables)
├── figures/
└── results/                    # métricas, coeficientes, predicciones
```

## Datos

[StatsBomb Open Data](https://github.com/statsbomb/open-data). Se usan los remates
de las cinco grandes ligas europeas 2015/16 para entrenar y evaluar, y los de los
Mundiales masculinos 2018 y 2022 y femeninos 2019 y 2023 para el contraste.

| Conjunto | Partidos | Remates sin penal |
|---|---|---|
| Premier League 2015/16 | 380 | 9.816 |
| La Liga 2015/16 | 380 | 9.070 |
| Serie A 2015/16 | 380 | 9.875 |
| Ligue 1 2015/16 | 377 | 8.720 |
| Bundesliga 2015/16 | 34 | 828 |
| Mundial 2018 / 2022 | 64 / 64 | 1.638 / 1.428 |
| Mundial Femenino 2019 / 2023 | 52 / 64 | 1.279 / 1.607 |

Notas sobre los datos:

- La Bundesliga 2015/16 tiene solo 34 partidos en los datos abiertos, y la Ligue 1 tiene 377.
- Los penales y las tandas de penales (period 5) quedan fuera de los modelos y se reportan aparte en `results/descriptivos.csv`.
- Todos los remates sin penal tienen freeze frame.

`data/raw/` no se versiona: se regenera con el script de descarga (~3 min). En
`data/processed/` se versionan los remates extraídos (`remates_*.parquet`, ~12 MB),
que evitan repetir la descarga. Las features (`features_*.parquet`) se regeneran en
segundos con `scripts/02_features.py` y no se versionan.

## Requisitos

Python 3.11 con las dependencias de `environment.yml`:

```
conda env create -f environment.yml
conda activate xg
```

## Uso

Desde la carpeta del proyecto, en este orden:

```
python scripts/01_descargar_remates.py      # descarga y extrae remates
python scripts/02_features.py               # variables, descriptivos y figuras exploratorias
python models/01_logistica_dist_angulo.py
python models/02_logistica_extendida.py
python models/03_gam.py
python models/04_gradient_boosting.py
python scripts/03_evaluar.py                # métricas y figuras en las ligas
python scripts/04_mundiales.py              # contraste con los Mundiales
```

La partición entre entrenamiento y test es por partido (80/20, estratificada por
liga, semilla fija en `scripts/comun.py`), así que todos los modelos se evalúan
sobre los mismos 310 partidos no vistos.

## Estado

Primera versión completa: revisión bibliográfica, seis modelos, evaluación en las
ligas y contraste con cuatro Mundiales. Pendientes posibles:

- Validación temporal: entrenar en una temporada y evaluar en otra, por ejemplo La Liga 2004–2020.
- Modelos jerárquicos con efecto por jugador.
- xG post-remate.
- Extender el contraste a la Euro y la Copa América.
