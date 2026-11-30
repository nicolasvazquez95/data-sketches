# Small data projects

Short, self-contained analyses: one question, real data, honest evaluation. Each project lives in its own folder with
its own README, dependencies and reproduction steps.

## Projects

### [Expected goals (xG)](goles-esperados/)
<a href="goles-esperados/"><img src="goles-esperados/figures/overview_models.png" width="100%" alt="xG models: log-loss by model and calibration"></a>

Six models of the probability that a football shot becomes a goal, trained on 30,596 shots from StatsBomb Open Data.
**An open model matches StatsBomb's commercial xG** (log-loss 0.254 vs. 0.257). Better features beat a fancier algorithm,
and models that see the defence transfer from club leagues to four World Cups without recalibration.

*Python · logistic regression, GAM, LightGBM · calibration · match-level bootstrap · distribution shift*

Data: <a href="https://github.com/statsbomb/open-data"><picture><source media="(prefers-color-scheme: dark)" srcset="goles-esperados/assets/hudl-statsbomb-logo-white.png"><img src="goles-esperados/assets/hudl-statsbomb-logo-default.png" height="18" alt="Hudl StatsBomb" align="absmiddle"></picture></a>

## Related projects (own repositories)

- [**awm-argentina**](https://github.com/nicolasvazquez95/awm-argentina): how concentrated is wealth in Latin America?
  A kinetic model of wealth exchange, fitted to survey microdata, tax records and WID for Argentina, Brazil, Chile and
  Uruguay. The answer hinges on how each source measures the top 1%.

## Conventions

- One folder per project, lower-case with hyphens: `my-project/`.
- Each project has a `README.md` with the question, findings, data, and how to reproduce it.
  [`_template/`](_template/) is the starting point.
- Dependencies are declared inside the project folder (`environment.yml`, `pyproject.toml`, `Project.toml`, ...),
  never at the root. Project-specific `.gitignore` rules go inside the project folder too.
- Heavy raw data are not versioned; each README says where to download them.

## License

[MIT](LICENSE). Third-party data keep their own terms (see each project's README).
