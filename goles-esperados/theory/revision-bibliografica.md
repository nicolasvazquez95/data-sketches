# Modelos de goles esperados (xG): revisión bibliográfica

Un modelo de goles esperados (xG) estima, para cada remate, la probabilidad de que termine en gol dadas sus circunstancias: dónde se remató, con qué parte del cuerpo, en qué tipo de jugada y, si hay datos, cómo estaban ubicados los rivales. La idea es vieja, ya que la regresión logística sobre remates aparece a fines de los noventa ([Pollard y Reep 1997](https://doi.org/10.1111/1467-9884.00108); [Ensum et al. 2005](https://doi.org/10.4324/9780203412992-78)). Lo que cambió en la última década es la cantidad y riqueza de los datos y la sofisticación de los modelos. La literatura coincide en tres puntos. La distancia y el ángulo explican la mayor parte de la señal. Agregar contexto (defensores, arquero, secuencia previa) mejora el ajuste de manera consistente pero moderada. Y el problema central ya no es discriminar goles de no-goles sino estar bien **calibrado** y no confundir ruido con habilidad. Esta revisión ordena esos resultados y termina con las preguntas que guían el resto del proyecto.

## Fundamentos

### Definición e interpretación

Formalmente, cada remate *i* es un ensayo de Bernoulli con resultado $Y_i \in \{0,1\}$ (gol o no gol), y un modelo xG estima $p_i = P(Y_i = 1 \mid \mathbf{x}_i)$ a partir de un vector de características $\mathbf{x}_i$. El valor es una propiedad de la *oportunidad*, no del remate efectivamente ejecutado. Un remate con xG = 0,3 es uno que, rematado por un jugador promedio en esas condiciones, entra tres de cada diez veces. Como el valor esperado es lineal, la suma $\sum_i p_i$ sobre los remates de un equipo en un partido es el número esperado de goles condicionado a las chances generadas, y la cantidad real de goles sigue una distribución Poisson-binomial con esos parámetros. Esto conecta el xG con la tradición de modelar goles como procesos de conteo, desde la Poisson de [Maher 1982](https://doi.org/10.1111/j.1467-9574.1982.tb00782.x) hasta la corrección de [Dixon y Coles 1997](https://doi.org/10.1111/1467-9876.00065). La diferencia es que el xG mide la calidad del proceso ofensivo en lugar de modelar el marcador.

La motivación práctica es la escasez de goles. Con dos o tres goles por partido, el marcador es una medida muy ruidosa del rendimiento. [Wunderlich et al. 2021](https://doi.org/10.1080/02640414.2021.1930685) codificaron manualmente siete temporadas de la Premier League y encontraron influencias aleatorias (desvíos, rebotes, errores) en casi la mitad de los goles. [Brechot y Flepp 2020](https://doi.org/10.1177/1527002519897962) muestran cómo usar el xG para detectar partidos y rachas en las que el resultado engaña sobre el rendimiento real de un equipo.

### Breve historia

El antecedente directo es el trabajo de [Pollard y Reep 1997](https://doi.org/10.1111/1467-9884.00108). A partir de datos notacionales de eventos definen el *yield* de una posesión como la probabilidad de marcar menos la de recibir un gol, y modelan con regresión logística la probabilidad de gol de cada remate. [Ensum et al. 2005](https://doi.org/10.4324/9780203412992-78) extienden ese enfoque con más factores y lo usan para comparar la calidad de chances creadas y concedidas por los semifinalistas del Mundial 2002. El término *expected goals* se popularizó en la analítica pública y comercial a comienzos de la década de 2010; suele citarse una entrada del blog de Opta de Sam Green (2012) como punto de difusión (literatura gris). En paralelo, los trabajos académicos con datos de eventos validaron la combinación de distancia y ángulo ([Rathke 2017](https://doi.org/10.14198/jhse.2017.12.proc2.05)) y la extendieron a otras ligas ([Fairchild et al. 2018](https://doi.org/10.3233/jsa-170207)). La llegada de los datos de tracking permitió incorporar la posición de todos los jugadores (Lucey et al. 2015, MIT Sloan, literatura gris; [Anzer y Bauer 2021](https://doi.org/10.3389/fspor.2021.624475)).

### Geometría del remate

Las dos variables canónicas son la distancia al centro del arco y el ángulo visible del arco. Si el remate se produce a distancia $x$ de la línea de fondo y con desvío lateral $y$ respecto del eje del arco, y el arco mide $w$ de ancho (7,32 m, u 8 yardas en las coordenadas de StatsBomb, cuya cancha es de 120 × 80 yardas con el arco rival en $x = 120$ entre $y = 36$ y $y = 44$), el ángulo subtendido por los postes cumple

$$\tan\theta = \frac{w\,x}{x^2 + y^2 - (w/2)^2},$$

que conviene calcular con `atan2` para que valga también cuando el denominador es negativo (remates muy cerca de la línea del arco). La distancia y el ángulo están correlacionadas, pero no son redundantes. Un remate cerca del banderín está cerca del arco y casi no lo ve. [Rathke 2017](https://doi.org/10.14198/jhse.2017.12.proc2.05) encuentra que la combinación de ambas variables predice mejor que cualquiera de las dos por separado, y [Cefis y Carpita 2024a](https://doi.org/10.1080/02331888.2024.2445305) reportan que, en ocho clasificadores distintos, las variables más influyentes son siempre la cercanía al arco, el ángulo de remate y el ángulo visual del rematador.

## Modelos y variables

### Variables explicativas

Más allá de la geometría, los modelos sobre datos de eventos agregan cuatro grupos de variables. La **parte del cuerpo** separa cabezazos de remates con el pie, y los cabezazos convierten bastante menos desde la misma posición. El **tipo de jugada** distingue juego abierto, contraataque, pelota parada y penal, que suele tratarse aparte con un valor casi constante. La **asistencia** registra si el pase previo fue un centro, un pase filtrado o un pase atrás. Las **marcas de contexto** indican si el remate fue de primera, tras una gambeta, bajo presión o un mano a mano.

El salto siguiente es incorporar la posición de los demás jugadores. Con un *freeze frame* (la foto de todos los jugadores en el instante del remate, que StatsBomb publica en sus datos abiertos) o con tracking completo se pueden contar los defensores dentro del triángulo pelota-postes, medir la distancia al defensor más cercano o ubicar al arquero. [Schulze et al. 2017](https://doi.org/10.1080/24733938.2017.1383628) muestran, en una muestra chica de un único equipo, que el efecto de la posición de los rivales depende de la zona: importa en remates cerrados y cercanos, no en los lejanos. [Anzer y Bauer 2021](https://doi.org/10.3389/fspor.2021.624475) construyen variables a mano a partir de tracking sincronizado con eventos en 105.627 remates de la Bundesliga y obtienen el mejor ajuste publicado hasta ese momento. [Bandara et al. 2024](https://doi.org/10.1371/journal.pone.0312278) muestran que la secuencia de eventos previa al remate agrega información significativa aun sin tracking.

Finalmente, algunos trabajos incorporan la identidad o el rol del rematador. [Mead et al. 2023](https://doi.org/10.1371/journal.pone.0282295) agregan habilidad del jugador y del equipo y variables psicológicas. [Hewitt y Karakuş 2023](https://doi.org/10.1016/j.fraope.2023.100034) entrenan modelos separados por posición y uno específico para Messi. [Scholtes y Karakuş 2024](https://doi.org/10.3389/fspor.2024.1348983) estiman efectos jerárquicos por jugador y por posición. Esto cambia la pregunta, porque el xG deja de describir la oportunidad para un jugador promedio. Es útil para estimar habilidad, pero ya no sirve como medida neutra de la calidad de la chance.

### Familias de modelos

La **regresión logística** sigue siendo el modelo de referencia:

$$\operatorname{logit}(p_i) = \beta_0 + \beta_1\,d_i + \beta_2\,\theta_i + \boldsymbol{\gamma}^\top \mathbf{z}_i,$$

donde $d_i$ es la distancia, $\theta_i$ el ángulo y $\mathbf{z}_i$ las variables categóricas. Sus ventajas son la interpretabilidad (cada coeficiente es un cambio en log-odds) y una calibración razonable cuando la forma funcional es adecuada. Su debilidad es que impone efectos lineales en la escala logit. Por eso es común transformar las variables (logaritmo de la distancia, ángulo en radianes) o reemplazar los términos lineales por funciones suaves, como en los **modelos aditivos generalizados** ([Hastie y Tibshirani 1986](https://doi.org/10.1214/ss/1177013604)). Un resultado interesante de [Cefis y Carpita 2024a](https://doi.org/10.1080/02331888.2024.2445305) es que la función de enlace importa. En su comparación, la regresión binaria con enlace *cloglog*, que es asimétrico y se ajusta bien a eventos raros, supera levemente a XGBoost.

Los **métodos de ensambles de árboles** (random forest, gradient boosting como XGBoost, [Chen y Guestrin 2016](https://doi.org/10.1145/2939672.2939785), o LightGBM) dominan los modelos industriales y buena parte de los académicos recientes ([Anzer y Bauer 2021](https://doi.org/10.3389/fspor.2021.624475); [Bandara et al. 2024](https://doi.org/10.1371/journal.pone.0312278); [Mead et al. 2023](https://doi.org/10.1371/journal.pone.0282295)). Capturan interacciones, como que el efecto del ángulo dependa de la distancia o del tipo de remate, sin especificarlas. Su costo es la interpretabilidad, que se recupera parcialmente con herramientas de IA explicable ([Çavuş y Biecek 2022](https://doi.org/10.1109/dsaa54385.2022.10032440), con 315.430 remates de las cinco grandes ligas) y que no siempre están bien calibrados de fábrica ([Niculescu-Mizil y Caruana 2005](https://doi.org/10.1145/1102351.1102430)).

Los **modelos bayesianos jerárquicos o mixtos** son la tercera vía. [Iapteff et al. 2025](https://doi.org/10.3389/fspor.2025.1504362) muestran que un modelo lineal generalizado mixto con solo siete variables (tipo y posición del remate, rivales cercanos) alcanza AUC = 0,781, frente a 0,801 del modelo propietario de StatsBomb, y que permite *transfer learning* con muestras chicas. [Scholtes y Karakuş 2024](https://doi.org/10.3389/fspor.2024.1348983) usan el mismo marco para separar efectos de jugador y de posición.

Las comparaciones publicadas sugieren que la familia de modelos importa menos que las variables disponibles. Una regresión binaria bien especificada empata o supera a XGBoost ([Cefis y Carpita 2024a](https://doi.org/10.1080/02331888.2024.2445305)), y un modelo mixto con siete variables queda a dos centésimas de AUC del modelo comercial ([Iapteff et al. 2025](https://doi.org/10.3389/fspor.2025.1504362)). En cambio, las mejoras grandes aparecen al sumar información de posición de los rivales o de la secuencia previa ([Anzer y Bauer 2021](https://doi.org/10.3389/fspor.2021.624475); [Bandara et al. 2024](https://doi.org/10.1371/journal.pone.0312278)). [Robberechts y Davis 2020](https://doi.org/10.1007/978-3-030-64912-8_2) estudian directamente cómo la cantidad y el tipo de datos disponibles condicionan la calidad de los modelos xG. La hipótesis de que «mejores variables» rinden más que «modelo más flexible» es una de las que este proyecto pone a prueba.

### Variantes y extensiones

El xG estándar es *pre-remate*: usa solo información anterior al contacto con la pelota. El **xG post-remate** (PSxG o xGOT) agrega la trayectoria y el punto donde la pelota cruza la línea del arco, y se usa sobre todo para evaluar arqueros. La idea tiene antecedentes en el ajuste por dificultad del porcentaje de atajadas de [Gelade 2014](https://doi.org/10.1515/jqas-2014-0004). [Ruiz-de-Alarcón-Quintero y De-la-Cruz-Torres 2024](https://doi.org/10.3390/data9090102) encuentran que el xGOT es el indicador que mejor sigue los goles en la liga española masculina 2023/24. [Baron et al. 2024](https://doi.org/10.1515/jqas-2022-0107) señalan que todas estas métricas valen cero para los remates desviados, que son casi dos tercios del total, y proponen un modelo generativo de trayectorias para extraer señal de habilidad también de esos remates.

En la otra dirección, el xG se generaliza a cualquier acción. Los modelos de **valor de acciones** como VAEP ([Decroos et al. 2019](https://doi.org/10.1145/3292500.3330758)) o el valor de los pases ([Bransen et al. 2019](https://doi.org/10.1515/jqas-2018-0020)) estiman cuánto cambia la probabilidad de marcar o recibir un gol con cada acción. El *expected threat* (xT, Singh 2018, literatura gris) hace lo mismo con una cadena de Markov sobre zonas de la cancha. El **valor esperado de la posesión** (EPV, [Fernández et al. 2021](https://doi.org/10.1007/s10994-021-05989-6)) descompone la probabilidad de gol de una posesión en submodelos de pase, conducción y remate a partir de tracking. Todos ellos contienen un modelo xG como componente.

## Evaluación y límites

### Cómo se evalúa un xG

Como el xG produce probabilidades, la evaluación debería usar **reglas de puntuación propias**, que se optimizan en expectativa solo si el modelo reporta la probabilidad verdadera ([Gneiting y Raftery 2007](https://doi.org/10.1198/016214506000001437)). Las dos habituales son la log-loss (entropía cruzada) y el **Brier score**, el error cuadrático medio de la probabilidad ([Brier 1950](https://doi.org/10.1175/1520-0493%281950%29078%3C0001:VOFEIT%3E2.0.CO;2)). Ambas deben compararse con el modelo trivial que asigna a todos los remates la tasa base de gol. El cociente entre ambos Brier (*Brier skill score*) dice qué fracción del error explica el modelo. El **AUC** ([Hanley y McNeil 1982](https://doi.org/10.1148/radiology.143.1.7063747)) mide solo la capacidad de ordenar y es insensible a la calibración, así que un modelo puede tener buen AUC y probabilidades sistemáticamente infladas. Por eso la **calibración** se evalúa aparte, con diagramas de confiabilidad que comparan la probabilidad media predicha y la frecuencia observada de gol por bins. Si hace falta, se corrige con un recalibrado posterior, por ejemplo con la regresión logística sobre las predicciones de Platt (1999) o con regresión isotónica ([Niculescu-Mizil y Caruana 2005](https://doi.org/10.1145/1102351.1102430)). Algunos trabajos, como [Anzer y Bauer 2021](https://doi.org/10.3389/fspor.2021.624475), reportan además el *ranked probability score*.

Hay dos advertencias metodológicas que resume [Davis et al. 2024](https://doi.org/10.1007/s10994-024-06585-0). La primera es que los remates no son independientes: los del mismo partido, equipo o jugador comparten contexto, así que la partición entre entrenamiento y test debe hacerse **por partido** (o por temporada) y no por remate. Si no, el rendimiento queda sobreestimado. La segunda es que hay que distinguir la evaluación del *modelo* (¿predice bien cada remate?) de la evaluación del *indicador* (¿el xG agregado sirve para lo que se usa, por ejemplo predecir resultados futuros?).

### Qué dice la evidencia

Como indicador, el xG supera a las estadísticas tradicionales. [Mead et al. 2023](https://doi.org/10.1371/journal.pone.0282295) encuentran que predice el éxito futuro de un equipo mejor que las estadísticas tradicionales. [Forcher et al. 2025](https://doi.org/10.3389/fspor.2025.1713852), con tres temporadas de la Bundesliga, encuentran que el xG del partido es el mejor descriptor de su resultado. Para predecir partidos *futuros*, en cambio, rinde algo mejor un modelo de valor de posesión (EPV). Es decir, el xG resume bien lo que pasó, pero deja afuera información sobre la calidad de un equipo que no termina en remate.

Como estimador de habilidad individual, el xG es más problemático. La diferencia entre goles y xG acumulado de un jugador tiene mucha varianza con los tamaños de muestra habituales, y [Davis y Robberechts 2024](https://arxiv.org/abs/2401.09940) (preprint) muestran además un sesgo sistemático. Como los mejores definidores rematan más, el modelo aprende en parte su habilidad y los acerca al promedio, lo que **subestima** cuánto superan a lo esperado. Proponen calibrar por subgrupos de jugadores, y con ese ajuste estiman que el modelo estándar subestima en 17 % los goles por encima de lo esperado de Messi. [Scholtes y Karakuş 2024](https://doi.org/10.3389/fspor.2024.1348983) llegan a una conclusión compatible por otra vía: los efectos de posición desaparecen al agregar buenas variables, pero los efectos por jugador persisten.

### Limitaciones y sesgos

Las limitaciones estructurales son conocidas:

- El xG solo existe cuando hay remate. Una jugada clarísima que termina en un mal control vale cero, y eso motiva los modelos de valor de posesión.
- Los datos de eventos se registran manualmente, y la codificación de variables como la presión o el tipo de pase varía entre proveedores y temporadas.
- La "probabilidad para un jugador promedio" depende de qué población de remates se use para entrenar. Un modelo entrenado en una liga describe al rematador y al arquero promedio *de esa liga*.

Este último punto es justamente el que menos se estudió.

### Transferencia entre competiciones

Casi todos los trabajos citados entrenan y evalúan dentro de la misma competición. Sin embargo, hay razones para esperar corrimientos de dominio. Los torneos de selecciones tienen menos partidos, equipos con niveles más dispares y estilos distintos. [Degrenne y Carling 2024](https://doi.org/10.3389/fspor.2024.1394621) documentan diferencias significativas en los patrones de gol entre los Mundiales de 2018 (récord de goles en contra y de pelota parada) y 2022 (más goles de juego abierto y mayor conversión sobre el xG). [Pappalardo et al. 2021](https://doi.org/10.1371/journal.pone.0255407) muestran que el fútbol femenino y el masculino se distinguen con claridad por la precisión del juego y la calidad de las acciones en los últimos Mundiales. Eso sugiere que un xG entrenado en ligas masculinas puede descalibrarse al aplicarse a torneos femeninos. Por ejemplo, si los arqueros están relativamente más exigidos, la misma posición de remate convertiría más. Hasta donde llega esta revisión, no encontramos una evaluación sistemática publicada de cuánto se descalibra un xG al cambiar de competición. Las bases consultadas fueron CrossRef, OpenAlex y arXiv, sin incluir los informes técnicos de proveedores.

## Preguntas para este proyecto

La revisión deja cuatro preguntas concretas que se pueden responder con los datos abiertos de StatsBomb ([repositorio open-data](https://github.com/statsbomb/open-data); los datos de Wyscout descritos por [Pappalardo et al. 2019](https://doi.org/10.1038/s41597-019-0247-7) serían una alternativa):

1. **¿Cuánto explican la distancia y el ángulo solos?** Una logística con dos variables establece la línea de base contra la que se miden las mejoras.
2. **¿Qué aporta más: un modelo más flexible o mejores variables?** Se compara una logística extendida, un modelo con splines y un gradient boosting, con y sin las variables del *freeze frame*, contra el xG propietario de StatsBomb.
3. **¿Están bien calibrados?** Se usan log-loss, Brier, AUC y diagramas de confiabilidad sobre partidos no vistos (partición por partido), y además se evalúa el indicador agregado: xG contra goles por equipo y temporada.
4. **¿Se transfieren a los Mundiales?** Se aplican los modelos entrenados en las cinco ligas 2015/16 a los Mundiales masculinos 2018 y 2022 y a los femeninos 2019 y 2023 sin reentrenar, se mide la descalibración y se evalúa si un recalibrado simple la corrige.

## Referencias

### Artículos y capítulos

- Anzer, G. y Bauer, P. (2021). A goal scoring probability model for shots based on synchronized positional and event data in football (soccer). *Frontiers in Sports and Active Living*, 3. https://doi.org/10.3389/fspor.2021.624475
- Bandara, I., Shelyag, S., Rajasegarar, S., Dwyer, D., Kim, E. y Angelova, M. (2024). Predicting goal probabilities with improved xG models using event sequences in association football. *PLOS ONE*, 19. https://doi.org/10.1371/journal.pone.0312278
- Baron, E., Sandholtz, N., Pleuler, D. y Chan, T. C. Y. (2024). Miss it like Messi: Extracting value from off-target shots in soccer. *Journal of Quantitative Analysis in Sports*. https://doi.org/10.1515/jqas-2022-0107
- Bransen, L., Van Haaren, J. y van de Velden, M. (2019). Measuring soccer players' contributions to chance creation by valuing their passes. *Journal of Quantitative Analysis in Sports*. https://doi.org/10.1515/jqas-2018-0020
- Brechot, M. y Flepp, R. (2020). Dealing with randomness in match outcomes: How to rethink performance evaluation in European club football using expected goals. *Journal of Sports Economics*. https://doi.org/10.1177/1527002519897962
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1). https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
- Çavuş, M. y Biecek, P. (2022). Explainable expected goal models for performance analysis in football analytics. *IEEE 9th International Conference on Data Science and Advanced Analytics (DSAA)*. https://doi.org/10.1109/DSAA54385.2022.10032440
- Cefis, M. y Carpita, M. (2024a). Accuracy and explainability of statistical and machine learning xG models in football. *Statistics*. https://doi.org/10.1080/02331888.2024.2445305
- Cefis, M. y Carpita, M. (2024b). A new xG model for football analytics. *Journal of the Operational Research Society*. https://doi.org/10.1080/01605682.2024.2323669
- Chen, T. y Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*. https://doi.org/10.1145/2939672.2939785
- Davis, J., Bransen, L., Devos, L., Jaspers, A., Meert, W., Robberechts, P., Van Haaren, J. y Van Roy, M. (2024). Methodology and evaluation in sports analytics: challenges, approaches, and lessons learned. *Machine Learning*. https://doi.org/10.1007/s10994-024-06585-0
- Davis, J. y Robberechts, P. (2024). Biases in expected goals models confound finishing ability. Preprint arXiv:2401.09940. https://arxiv.org/abs/2401.09940
- Decroos, T., Bransen, L., Van Haaren, J. y Davis, J. (2019). Actions speak louder than goals: Valuing player actions in soccer. *Proceedings of the 25th ACM SIGKDD*. https://doi.org/10.1145/3292500.3330758
- Degrenne, O. y Carling, C. (2024). Comparison of goalscoring patterns between the 2018 and 2022 FIFA World Cups. *Frontiers in Sports and Active Living*. https://doi.org/10.3389/fspor.2024.1394621
- Dixon, M. J. y Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *Journal of the Royal Statistical Society: Series C*, 46(2). https://doi.org/10.1111/1467-9876.00065
- Ensum, J., Pollard, R. y Taylor, S. (2005). Applications of logistic regression to shots at goal in association football. En *Science and Football V*. Routledge. https://doi.org/10.4324/9780203412992-78
- Fairchild, A., Pelechrinis, K. y Kokkodis, M. (2018). Spatial analysis of shots in MLS: A model for expected goals and fractal dimensionality. *Journal of Sports Analytics*. https://doi.org/10.3233/JSA-170207
- Fernández, J., Bornn, L. y Cervone, D. (2021). A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions. *Machine Learning*. https://doi.org/10.1007/s10994-021-05989-6
- Forcher, L., Forcher, L., Wöll, A. y Altmann, S. (2025). AI in Bundesliga match analysis: expected possession value (EPV) vs. expected goals (xG) to predict match outcomes in soccer. *Frontiers in Sports and Active Living*. https://doi.org/10.3389/fspor.2025.1713852
- Gelade, G. A. (2014). Evaluating the ability of goalkeepers in English Premier League football. *Journal of Quantitative Analysis in Sports*. https://doi.org/10.1515/jqas-2014-0004
- Gneiting, T. y Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477). https://doi.org/10.1198/016214506000001437
- Hanley, J. A. y McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1). https://doi.org/10.1148/radiology.143.1.7063747
- Hastie, T. y Tibshirani, R. (1986). Generalized additive models. *Statistical Science*, 1(3). https://doi.org/10.1214/ss/1177013604
- Hewitt, J. H. y Karakuş, O. (2023). A machine learning approach for player and position adjusted expected goals in football (soccer). *Franklin Open*. https://doi.org/10.1016/j.fraope.2023.100034
- Iapteff, L., Le Coz, S., Rioland, M., Houde, T., Carling, C. e Imbach, F. (2025). Toward interpretable expected goals modeling using Bayesian mixed models. *Frontiers in Sports and Active Living*. https://doi.org/10.3389/fspor.2025.1504362
- Maher, M. J. (1982). Modelling association football scores. *Statistica Neerlandica*, 36(3). https://doi.org/10.1111/j.1467-9574.1982.tb00782.x
- Mead, J., O'Hare, A. y McMenemy, P. (2023). Expected goals in football: Improving model performance and demonstrating value. *PLOS ONE*, 18. https://doi.org/10.1371/journal.pone.0282295
- Niculescu-Mizil, A. y Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd ICML*. https://doi.org/10.1145/1102351.1102430
- Pappalardo, L., Cintia, P., Rossi, A. et al. (2019). A public data set of spatio-temporal match events in soccer competitions. *Scientific Data*, 6. https://doi.org/10.1038/s41597-019-0247-7
- Pappalardo, L., Rossi, A., Natilli, M. y Cintia, P. (2021). Explaining the difference between men's and women's football. *PLOS ONE*, 16. https://doi.org/10.1371/journal.pone.0255407
- Pollard, R. y Reep, C. (1997). Measuring the effectiveness of playing strategies at soccer. *Journal of the Royal Statistical Society: Series D (The Statistician)*, 46(4). https://doi.org/10.1111/1467-9884.00108
- Rathke, A. (2017). An examination of expected goals and shot efficiency in soccer. *Journal of Human Sport and Exercise*, 12(2proc). https://doi.org/10.14198/jhse.2017.12.Proc2.05
- Robberechts, P. y Davis, J. (2020). How data availability affects the ability to learn good xG models. En *Machine Learning and Data Mining for Sports Analytics* (CCIS 1324). Springer. https://doi.org/10.1007/978-3-030-64912-8_2
- Ruiz-de-Alarcón-Quintero, A. y De-la-Cruz-Torres, B. (2024). An expected goals on target (xGOT) metric as a new metric for analyzing elite soccer player performance. *Data*, 9(9). https://doi.org/10.3390/data9090102
- Scholtes, A. y Karakuş, O. (2024). Bayes-xG: player and position correction on expected goals (xG) using Bayesian hierarchical approach. *Frontiers in Sports and Active Living*. https://doi.org/10.3389/fspor.2024.1348983
- Schulze, E., Mendes, B., Maurício, N., Furtado, B., Cesário, N., Carriço, S. y Meyer, T. (2017). Effects of positional variables on shooting outcome in elite football. *Science and Medicine in Football*. https://doi.org/10.1080/24733938.2017.1383628
- Wunderlich, F., Seck, A. y Memmert, D. (2021). The influence of randomness on goals in football decreases over time. *Journal of Sports Sciences*. https://doi.org/10.1080/02640414.2021.1930685

### Literatura gris y software

Estos trabajos no tienen DOI y no fueron verificados en bases académicas.

- Green, S. (2012). *Assessing the performance of Premier League goalscorers*. Blog de OptaPro.
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*.
- Lucey, P., Bialkowski, A., Monfort, M. et al. (2015). "Quality vs quantity": Improved shot prediction in soccer using strategic features from spatiotemporal data. *MIT Sloan Sports Analytics Conference*.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. En *Advances in Large Margin Classifiers*. MIT Press.
- Singh, K. (2018). *Introducing Expected Threat (xT)*. Blog personal.
- StatsBomb (s. f.). *StatsBomb Open Data*. https://github.com/statsbomb/open-data
