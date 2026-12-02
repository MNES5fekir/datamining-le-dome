# Question 5 — prédire la consommation au bar

## Résultat pour la direction

Sur 700 billets distincts, 686 ont une consommation connue : 614 positives et 72 nulles. Le KNN retenu utilise 5 voisins. Testé sur 174 billets de 19 événements absents de l'entraînement, il prédit une consommation pour tous : 155 bonnes réponses et 19 faux positifs. Son exactitude est de 89,08 %, comme celle de la règle qui prédit systématiquement la classe majoritaire ; l'exactitude équilibrée est de 50 %. Le modèle ne démontre aucun gain de classification sur ce test et ne doit pas servir seul à dimensionner les stocks.

## Méthode et contrôles

Les 820 lignes de billets comprennent 120 doublons exacts. Après leur suppression, les identifiants sont uniques. Le chargeur commun `src/nettoyage.py` déduplique les événements ; la jointure contrôlée conserve les 700 billets. Les 14 consommations inconnues restent inconnues et sont exclues de l'apprentissage et du test. Trois prix nuls sont conservés sans supposer qu'il s'agit d'invitations.

Les variables sont le prix payé, le délai d'achat, la capacité, la zone, l'historique « déjà venu » et le genre. Leur disponibilité au moment de l'achat doit être confirmée. Ni la consommation, ni l'arrivée, ni le retour à la saison suivante ne sont utilisés en entrée. Les événements sont séparés entre entraînement et test ; k est choisi par validation croisée groupée sur l'entraînement. Les transformations sont apprises à l'intérieur de chaque pli. Le KNN et ces principes sont présentés dans `KNN.pdf`, pages 13, 16–17 et 21 ; la séparation entraînement/test et la comparaison à une classe majoritaire figurent dans `KNN_TP.pdf`, pages 3–4. `GroupKFold`, l'encodage des catégories et les métriques détaillées sont des compléments non explicitement retrouvés dans les supports consultés.

Le diagnostic sur l'entraînement a comparé plusieurs choix de variables : les essais avec âge ou notoriété n'améliorent pas la référence sur ces plis et leur disponibilité à l'achat n'est pas établie. Ces essais sont exploratoires. Le test a déjà été observé ; il ne constitue pas un nouveau test vierge pour une future configuration. La séparation n'est pas chronologique : il faut une nouvelle évaluation respectant la date à laquelle les consommations d'entraînement sont connues.

## Reproduction

Depuis la racine du dépôt, avec Python 3.10 :

```powershell
python -m pip install -r requirements-q5.txt
python src/q5_bar.py
python src/diagnostic_q5.py
python -m unittest discover -s tests -p "test_q5*.py" -v
```

Le notebook `notebooks/Q5_consommation_bar.ipynb` nécessite aussi Jupyter. Les fichiers de résultat sont dans `resultats/` et le graphique dans `figures/`. Voir `FICHE_Q5.md` pour les explications et la préparation orale. La copie de travail et les CSV du groupe ne sont pas modifiés.
