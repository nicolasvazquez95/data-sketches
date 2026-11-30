# Expected goals (xG): an open model that matches the commercial one

**Six models of the probability that a football shot ends in a goal, trained on 30,596 shots from StatsBomb's open
data, evaluated on 7,713 shots from unseen matches and then, without retraining, on four World Cups.**

<p align="center"><img src="figures/overview_shotmap.png" width="70%" alt="Shots from unseen matches on half a pitch, coloured by predicted xG"></p>

<p align="center">
  Data:&nbsp;
  <a href="https://github.com/statsbomb/open-data">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/hudl-statsbomb-logo-white.png">
      <img src="assets/hudl-statsbomb-logo-default.png" height="22" alt="Hudl StatsBomb">
    </picture>
  </a>
</p>

## The question

An expected-goals model scores each shot by how likely it is to go in, given where it was taken from, with which part of
the body, after what kind of pass, and where the defenders and goalkeeper were. It is the basic metric of modern
football analytics. I asked four questions:

1. How much do distance and angle alone explain?
2. What helps more: a more flexible algorithm or better features?
3. Are the predicted probabilities calibrated on matches the model has never seen?
4. Does a model trained on European club leagues still work on men's and women's World Cups?

## Key findings

**1. Features matter more than the algorithm.**
Adding event features (body part, play pattern, assist type) cuts the log-loss by 0.022. Adding the positions of
defenders and the goalkeeper at the moment of the shot cuts it by another 0.007–0.009. With the *same* features,
replacing logistic regression with gradient boosting (LightGBM) gains almost nothing: −0.0006 without defender features
(95% CI [−0.002, 0.001]) and −0.002 with them. Cross-validation picked trees with only 3 leaves, so the boosted model is
nearly additive: there are few interactions that a well-specified linear model misses.

<p align="center"><img src="figures/overview_models.png" width="100%" alt="Log-loss by model with confidence intervals, and calibration curves"></p>

**2. An open model matches StatsBomb's commercial xG.**
The best model reaches log-loss 0.254 and AUC 0.815, against 0.257 and 0.808 for StatsBomb's own xG. The difference is not
significant, and a plain logistic regression with the same features is just as good.

**3. All models are well calibrated on unseen matches.**
Expected calibration error ranges from 0.004 to 0.011, with calibration slopes between 0.95 and 1.00.

**4. Trained on clubs, it transfers to World Cups, if it can see the defence.**
At World Cups, players shoot from geometrically better positions, but with more defenders in the way. A model that knows
only distance and angle therefore over-predicts goals: goals/xG = 0.83 at the 2018 men's World Cup and 0.75 at the 2023
women's World Cup, both significantly below 1. Models with defender features account for this, and stay compatible with
1 in all four tournaments without any recalibration.

<p align="center"><img src="figures/overview_world_cups.png" width="85%" alt="Goals divided by xG per competition and model"></p>

**5. As a team metric, xG predicts future goals better than goals do.**
Per-match xG from the first half of the season predicts goals in the second half with r = 0.77, against 0.68 for goals
and 0.66 for shots (the intervals overlap).

## Data

<a href="https://github.com/statsbomb/open-data"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/hudl-statsbomb-logo-white.png"><img src="assets/hudl-statsbomb-logo-default.png" height="22" alt="Hudl StatsBomb"></picture></a>

[StatsBomb Open Data](https://github.com/statsbomb/open-data). Data provided by StatsBomb. Under the
[StatsBomb Public Data User Agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf) the data cannot
be redistributed, so this repository versions only aggregated results and figures: the shot-level files are rebuilt by
the pipeline below.

| Set | Matches | Non-penalty shots | Use |
|---|---|---|---|
| Premier League, La Liga, Serie A, Ligue 1 2015/16 | 1,517 | 37,481 | training (80%) and test (20%, split by match) |
| Bundesliga 2015/16 (only 34 matches in the open data) | 34 | 828 | same |
| Men's World Cups 2018 and 2022 | 128 | 3,066 | transfer test |
| Women's World Cups 2019 and 2023 | 116 | 2,886 | transfer test |

Every shot comes with a *freeze frame*: the positions of all visible players at the moment of the shot. Penalties are
excluded from the models and reported separately.

## Methods

- **Leakage-free split.** Train/test is split by match (80/20, stratified by league, fixed seed), so all models are
  scored on the same 310 unseen matches.
- **Models:** logistic regression (distance + angle; extended with event features; with and without freeze-frame
  features), a GAM with cubic splines and a tensor-product distance × angle term, and LightGBM, with hyperparameters
  chosen by cross-validation.
- **Feature engineering from tracking snapshots:** defenders inside the triangle between the ball and the posts, nearest
  opponent, goalkeeper position relative to the shooter and the goal, assist type.
- **Evaluation:** log-loss, Brier skill score, AUC, expected calibration error, calibration slope and intercept, and
  goals/xG. Confidence intervals come from a bootstrap over *matches*, since shots in the same match are not independent.
  Model comparisons use paired bootstrap differences.
- **Distribution shift:** the World Cup test checks whether recalibration (intercept or Platt scaling, cross-validated
  within each tournament) helps. It only helps the distance-and-angle model.

## Limitations

- One training season (2015/16), so drift across seasons is not tested.
- The open data have only 34 Bundesliga matches.
- No shooter or goalkeeper skill: the xG describes an average player from the 2015/16 leagues.
- `under_pressure` seems to be coded differently at the 2023 women's World Cup (41% of shots vs. 17–26% elsewhere).

## Repository

```
scripts/      data pipeline: download, features, evaluation, World Cups, README figures
  comun.py                  paths, shot geometry, features, split, plotting helpers
  metricas.py               log-loss, Brier, AUC, ECE, calibration, bootstrap
  01_descargar_remates.py   download and extract shots (~3 min)
  02_features.py            features and exploratory figures
  03_evaluar.py             metrics on the held-out league matches
  04_mundiales.py           transfer to the World Cups
  05_overview_figures.py    README figures (seconds, after the pipeline)
models/       one script per model (logistic, extended logistic, GAM, LightGBM)
data/         StatsBomb data, not versioned (rebuilt by the pipeline)
results/      metrics and coefficients (versioned); per-shot predictions are rebuilt by the pipeline
figures/      all figures
theory/       literature review (Spanish)
summary.md    full write-up with every table (Spanish)
```

## Reproduce

```bash
conda env create -f environment.yml
conda activate xg
```

Then, from the project folder:

```bash
python scripts/01_descargar_remates.py    # downloads StatsBomb Open Data and extracts the shots (~3 min)
python scripts/02_features.py
python models/01_logistica_dist_angulo.py
python models/02_logistica_extendida.py
python models/03_gam.py
python models/04_gradient_boosting.py
python scripts/03_evaluar.py
python scripts/04_mundiales.py
python scripts/05_overview_figures.py     # README figures
```

## Possible extensions

- Temporal validation: train on one season and test on another (for example, La Liga 2004–2020).
- Hierarchical models with shooter and goalkeeper effects.
- Post-shot xG (using where the shot was placed).
- A model trained specifically on national-team or women's football.

## More detail

- [`summary.md`](summary.md): every table and figure, with confidence intervals (Spanish).
- [`theory/revision-bibliografica.md`](theory/revision-bibliografica.md): literature review of xG models (Spanish).
