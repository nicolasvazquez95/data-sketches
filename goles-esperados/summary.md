# Resumen: modelos de goles esperados (xG)

Se ajustaron seis modelos xG sobre 30.596 remates sin penal de entrenamiento de las
cinco grandes ligas 2015/16 (StatsBomb Open Data). Se evaluaron sobre 7.713 remates de 310
partidos no vistos y, sin reentrenar, sobre 5.952 remates de cuatro Mundiales (masculinos
2018 y 2022, femeninos 2019 y 2023). Se usó como referencia el xG propietario de StatsBomb.
La teoría está en [`theory/revision-bibliografica.md`](theory/revision-bibliografica.md) y
el detalle de cómo reproducir todo en el [`README.md`](README.md).

## Hallazgos principales

1. **Lo que manda son las variables, no el algoritmo.** Pasar de distancia y ángulo a las variables de evento (cuerpo, tipo de jugada, pase previo, contexto) baja la log-loss en 0,022. Sumar el freeze frame (defensores en el cono, rival más cercano, arquero) la baja otros 0,007–0,009. Ambas mejoras son claras en el bootstrap pareado. Con las mismas variables, cambiar la logística por gradient boosting no mejora nada sin freeze frame (−0,0006, IC [−0,002; 0,001]) y mejora apenas con freeze frame (−0,002, IC [−0,005; −0,0001]).
2. **Un modelo abierto iguala al de StatsBomb.** El mejor modelo, boosting + freeze frame, tiene log-loss 0,254 y AUC 0,815, frente a 0,257 y 0,808 del xG de StatsBomb, y la diferencia no es significativa. La logística extendida con freeze frame queda en el mismo nivel (diferencia −0,0001).
3. **Todos los modelos están bien calibrados en partidos no vistos.** El error de calibración esperado va de 0,004 (GAM) a 0,011 (logística simple), y las pendientes de calibración van de 0,95 a 1,00. El xG de StatsBomb subestima levemente el total de goles en el test (goles/xG = 1,07, IC [1,01; 1,14]), algo que no les pasa a los modelos entrenados con estos datos.
4. **Como indicador, el xG supera a goles y remates.** En el test, el xG agregado por equipo correlaciona r = 0,87 con los goles. El xG por partido de la primera mitad de temporada predice los goles de la segunda mitad con r = 0,77, contra 0,68 de los goles y 0,66 de los remates, aunque los intervalos se solapan.
5. **Los modelos se transfieren a los Mundiales si tienen contexto defensivo.** Con freeze frame, la AUC en los Mundiales va de 0,785 a 0,838 (0,815 en las ligas). Para la logística extendida y el boosting con freeze frame, goles/xG es compatible con 1 en los cuatro torneos. La logística con solo distancia y ángulo, en cambio, sobreestima los goles en el Mundial 2018 (goles/xG = 0,83, IC [0,69; 0,97]) y en el Mundial Femenino 2023 (0,75, IC [0,63; 0,90]).

## 1. Datos y análisis exploratorio

![Mapa de remates y tasa de gol](figures/mapa_remates.png)

![Tasa de gol según distancia y ángulo](figures/gol_vs_distancia_angulo.png)

La conversión cae de forma casi exponencial con la distancia. Ronda el 75 % para remates con el pie a menos de 4 m y baja de 5 % más allá de 20 m. A igual distancia, un cabezazo convierte la mitad o menos que un remate con el pie. La tasa de gol sin penales va de 8,2 % (Mundial 2018) a 10,6 % (Mundial 2022) entre competiciones:

![Tasa de gol por competición](figures/tasa_gol_por_competicion.png)

Los penales se excluyen de los modelos. StatsBomb les asigna un xG constante de 0,784, y la conversión observada fue 75,1 % en las ligas (308 de 410) y 73,3 % en los Mundiales (77 de 105), sin contar tandas. Detalle en `results/descriptivos.csv`.

## 2. Modelos

| Modelo | Script | Variables |
|---|---|---|
| Logística (dist + áng) | `models/01_logistica_dist_angulo.py` | distancia, ángulo |
| Logística extendida | `models/02_logistica_extendida.py` | + cuerpo, tipo de jugada, técnica, pase previo, contexto, interacciones |
| Logística ext. + FF | `models/02_logistica_extendida.py` | + freeze frame |
| GAM + FF | `models/03_gam.py` | splines cúbicos y producto tensorial dist × áng, L2 por CV |
| Boosting | `models/04_gradient_boosting.py` | LightGBM, variables de evento |
| Boosting + FF | `models/04_gradient_boosting.py` | LightGBM, + freeze frame |

La logística simple da $\operatorname{logit} p = -1{,}64 - 0{,}084\,d + 1{,}24\,\theta$, con $d$ en metros y $\theta$ en radianes. Cada metro adicional multiplica las chances (odds) por 0,92. En la logística con freeze frame, cada defensor dentro del triángulo pelota-postes multiplica las chances por 0,70, tener al arquero en ese triángulo por 0,62 y un pase filtrado previo por 1,96 (`results/coef_*.csv`). En el boosting, la variable de mayor ganancia es la distancia entre el arquero y el rematador (38 %), seguida por el ángulo (24 %).

Un detalle que refuerza el hallazgo 1 es que la validación cruzada eligió árboles de solo 3 hojas para el boosting. Un ensamble así es casi aditivo, o sea que hay pocas interacciones complejas que un modelo lineal bien especificado no capte.

![Superficie de xG de la logística simple](figures/superficie_xg_logistica.png)

## 3. Ajuste en las ligas (partidos no vistos)

| Modelo | Log-loss | Brier | Brier skill | AUC | ECE | Pendiente de calibración | Goles / xG |
|---|---|---|---|---|---|---|---|
| Modelo nulo (tasa base) | 0,320 | 0,0882 | 0 | 0,500 | — | — | 1,03 |
| Logística (dist + áng) | 0,285 | 0,0807 | 0,085 | 0,742 | 0,011 | 0,97 | 1,05 |
| Logística extendida | 0,263 | 0,0750 | 0,150 | 0,796 | 0,008 | 0,95 | 1,03 |
| Logística ext. + FF | 0,256 | 0,0735 | 0,167 | 0,812 | 0,007 | 0,96 | 1,03 |
| GAM + FF | 0,255 | 0,0730 | 0,172 | 0,814 | 0,004 | 0,97 | 1,03 |
| Boosting | 0,263 | 0,0750 | 0,150 | 0,798 | 0,007 | 0,95 | 1,02 |
| **Boosting + FF** | **0,254** | 0,0726 | 0,177 | **0,815** | 0,007 | 0,97 | 1,04 |
| StatsBomb | 0,257 | **0,0724** | **0,179** | 0,808 | 0,010 | 1,00 | 1,07 |

Las tablas completas, con IC 95 % por bootstrap de partidos, están en `results/metricas_ligas.csv`, y las diferencias pareadas entre modelos en `results/diferencias_pareadas_ligas.csv`.

![Calibración en las ligas](figures/calibracion_ligas.png)

![Curvas ROC](figures/roc_ligas.png)

![xG contra goles por equipo y poder predictivo](figures/xg_vs_goles_equipos.png)

## 4. Contraste con los Mundiales

![Goles sobre xG por competición](figures/goles_sobre_xg_competicion.png)

La capacidad de ordenar remates se mantiene en los torneos de selecciones: con freeze frame, la AUC baja un poco en 2018 y en el femenino 2023 y sube en 2022 y en el femenino 2019. Lo que cambia es el nivel. La logística simple sobreestima porque en los Mundiales, sobre todo en los femeninos, se remata desde posiciones geométricamente mejores pero más defendidas (`results/contexto_competiciones.csv`):

| | Test ligas | Mundial 2018 | Mundial 2022 | Fem. 2019 | Fem. 2023 |
|---|---|---|---|---|---|
| Distancia media (m) | 17,95 | 17,68 | 16,85 | 17,21 | 16,25 |
| Ángulo medio (°) | 24,7 | 25,3 | 26,0 | 26,9 | 27,7 |
| Defensores en el cono | 0,78 | 0,79 | 0,79 | 0,89 | 1,00 |
| Rival más cercano (m) | 2,83 | 3,06 | 2,59 | 2,44 | 2,27 |
| % cabezazos | 16,2 | 18,9 | 17,6 | 19,2 | 21,0 |
| xG medio, logística simple | 0,093 | 0,099 | 0,103 | 0,107 | 0,112 |
| xG medio, boosting + FF | 0,094 | 0,090 | 0,100 | 0,092 | 0,090 |
| Tasa de gol observada | 0,098 | 0,082 | 0,106 | 0,093 | 0,084 |

Los modelos con freeze frame "ven" la defensa y compensan, y por eso no necesitan recalibrarse. Una recalibración simple (intercepto o Platt), estimada con validación cruzada dentro de cada torneo, mejora claramente solo a la logística simple en 2018 y en el femenino 2023 (−0,0015 y −0,0036 de log-loss). En los modelos con freeze frame los cambios son chicos (|Δ| ≤ 0,004) y fuera de 2018 casi siempre empeoran (`results/recalibracion_mundiales.csv`). Con ~1.500 remates por torneo no hay datos suficientes para estimar correcciones finas. El Mundial 2018 convierte por debajo de lo esperado (0,92 con boosting + FF) y el 2022 por encima (1,07), pero ninguno de los dos desvíos es significativo. El patrón coincide con lo que reportan Degrenne y Carling (2024) con datos de otro proveedor.

![Calibración en los Mundiales](figures/calibracion_mundiales.png)

![xG contra goles por selección](figures/xg_vs_goles_selecciones.png)

La pregunta era si los Mundiales justificaban un proyecto aparte. Con estos resultados no hace falta, porque un modelo de ligas con freeze frame se transfiere sin ajustes. Un proyecto separado tendría sentido para otra pregunta, por ejemplo entrenar un xG específico de fútbol femenino o de selecciones juntando Euro, Copa América y Mundiales, y ver si supera al de ligas.

## Limitaciones

- La Bundesliga 2015/16 tiene solo 34 partidos en los datos abiertos; el conjunto de ligas es, en la práctica, de cuatro ligas y media.
- Se usa una sola temporada de entrenamiento, así que no se evaluó la deriva temporal entre temporadas.
- La variable `under_pressure` parece codificada de forma distinta en el Mundial Femenino 2023 (41 % de remates bajo presión contra 17–26 % en el resto), lo que sugiere un cambio en la recolección de datos.
- Los IC son por bootstrap de partidos. Los IC del indicador por mitades de temporada se calcularon por bootstrap de equipos (80 equipos).
- No se modeló la habilidad del rematador ni del arquero. Los xG describen al rematador y al arquero promedio de las ligas 2015/16.
