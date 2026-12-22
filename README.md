# Projet TP — Prédiction de l'équilibre de Nash en stratégies mixtes (M2 MIV, Théorie des jeux)

* `projet2 rapport.pdf` : rapport (Partie I + Partie II).
* `presentation_nash.pdf` : support de présentation.
* `notebook_entrainement_complet_macbook_m3.ipynb` : entraînement et évaluation de tous les modèles de la Partie II, avec explications.
* `nashlab/` : code. `games.py` (jeux, exploitabilité), `solvers.py` + `lemke_howson.py` + `support_enumeration.py` (références exactes, NumPy),
  `ga/` (Partie I : GA, duel, objectifs `exploit` / `indiff`), `nn/` (Partie II : données, modèles, pertes, entraînement).
* `scripts/` : `part1_known.py`, `part1_benchmark.py`, `part2_make_data.py`, `part2_train.py <mlp|exchange|axial> <expl|sup|mix>`, `part2_eval.py`, `make_figures.py`.
* `results/` : CSV des expériences, modèles entraînés par les scripts (`results/models/`) et par le notebook (`results/nb_runs/`). `data/` : jeux de données. `figures/`.

Dépendances : numpy (Partie I), torch, pandas, matplotlib, scipy (non requis par le noyau). Python 3.10+.
