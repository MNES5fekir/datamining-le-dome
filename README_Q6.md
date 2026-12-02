# Question 6 — ciblage par événement

## Résultat pour la direction

Le score du KNN de la question 5 est la proportion de voisins ayant consommé ; sa calibration n'est pas démontrée. Pour chaque événement, on trie les billets par score décroissant, puis par identifiant en cas d'égalité, et on sélectionne au maximum 3 000 billets. Les identifiants sont des billets, pas nécessairement des personnes distinctes.

Le plafond réel ne contraint aucun événement de l'échantillon : sur le test historique, les 174 billets sont tous sélectionnés. Avec un quota pédagogique de trois billets par événement, le modèle retient 49 consommateurs sur 57, contre 50 pour une référence arbitraire par identifiant et 51,17 attendus en moyenne pour un tirage aléatoire uniforme. Ce résultat observé ne valide pas commercialement le classement ; il ne prouve pas non plus une infériorité systématique du modèle dans la population.

Les scores du test valent seulement 0,6, 0,8 ou 1,0. Une égalité entre les rangs 3 et 4 apparaît dans 18 des 19 événements : le départage par identifiant influence donc la sélection. Parmi les 108 billets au score 1,0, 13 n'ont pas consommé. Cinq votes favorables ne garantissent pas la consommation.

Ne pas automatiser ce ciblage sur la base de ce test. Il faut davantage de données, confirmer les variables connues à l'achat et évaluer sur de nouvelles soirées de façon chronologique. Le modèle estime une consommation, pas l'effet causal d'une offre ; un groupe témoin est nécessaire pour estimer les ventes supplémentaires.

## Reproduction

Cette contribution dépend de `src/q5_bar.py`, de la préparation des données et de la sélection de k de la branche Q5. Depuis la racine du dépôt :

```powershell
python -m pip install -r requirements-q5.txt
python src/q6_bar.py
python -m unittest discover -s tests -p "test_q*.py" -v
```

Les indicateurs et classements sont écrits dans `resultats/`. `q6_ciblage_bar.csv` utilise un modèle réentraîné sur toutes les cibles connues : c'est une illustration descriptive, pas une évaluation indépendante. Le test historique a déjà été observé et ne peut pas valider une future configuration. Les données sources et les fichiers des collègues ne sont pas modifiés.

`KNN.pdf`, page 21, présente `predict_proba()` et les proportions de votes ; l'encodage, la validation groupée et l'espérance aléatoire sont des compléments expliqués dans `FICHE_Q6.md`.
