# Question 5 — Qui va consommer au bar ?

Le partenaire restauration voudrait savoir, au moment de la vente d'un billet, si le spectateur consommera au bar. On cherche donc à prédire une réponse « oui » ou « non », pas un montant.

## Ce que donnent les données

Le fichier contient 820 lignes de billets. Après retrait de 120 doublons exacts, il reste 700 billets différents. La consommation est positive pour 614 d'entre eux, nulle pour 72 et inconnue pour 14. On a gardé ces 14 valeurs comme manquantes : elles ne servent ni à entraîner le modèle ni à le tester.

Sur les 174 billets du test, le modèle prédit que tout le monde consommera. Il a raison pour 155 billets et se trompe pour les 19 autres. Son exactitude est de **89,08 %**, mais une règle qui répond toujours « oui » fait exactement aussi bien. L'exactitude équilibrée est de **50 %** : le modèle ne repère aucun des non-consommateurs dans ce test. Il ne suffit donc pas pour dimensionner les stocks du bar.

## Comment on a procédé

On utilise un KNN : pour classer un billet, le modèle regarde les billets qui lui ressemblent le plus. Les variables retenues sont le prix payé, le délai d'achat, la capacité de la salle, la zone, le fait d'être déjà venu et le genre de l'événement. Il reste à confirmer que toutes ces informations sont bien disponibles au moment de l'achat. On n'utilise pas l'heure d'arrivée ni le retour à la saison suivante, car ces informations viennent après.

La jointure avec les événements est vérifiée : elle conserve les 700 billets et n'en multiplie aucun. Les trois billets dont le prix est nul sont conservés, leur statut n'étant pas confirmé.

On a séparé les événements en deux groupes : 75 pour l'entraînement et 19 pour le test. On a ensuite comparé plusieurs nombres de voisins sur les événements d'entraînement, avec une validation croisée. Le meilleur résultat sur ces plis est obtenu avec **5 voisins** : 52,68 % d'exactitude équilibrée en moyenne, avec un écart-type de 2,65 points entre plis. Les variables numériques sont standardisées et les catégories encodées à l'intérieur du pipeline pour éviter d'apprendre les transformations sur la partie mise de côté.

On a aussi essayé d'ajouter l'âge et la notoriété, et de retirer certaines variables. Ces essais n'améliorent pas la moyenne de la référence sur les plis d'entraînement. Ils restent exploratoires et ne prouvent pas qu'aucune autre configuration ne puisse fonctionner.

La séparation par événement ne suffit pas à simuler une utilisation réelle : elle n'est pas chronologique. Il faudrait vérifier que les consommations utilisées pour l'entraînement étaient connues avant chaque achat à prédire, puis tester le modèle sur de nouvelles soirées. Le test présenté ici ayant déjà été examiné, il ne peut pas servir de nouveau test indépendant pour choisir une autre configuration.

Le KNN, la standardisation, le pipeline et les scores sont présentés dans `KNN.pdf`, pages 13, 16–17 et 21. La séparation entraînement/test et la comparaison à la classe majoritaire figurent dans `KNN_TP.pdf`, pages 3–4. `GroupKFold`, l'encodage des catégories et les métriques détaillées complètent ces méthodes ; ils n'ont pas été retrouvés explicitement dans les supports consultés.

## Lancer l'analyse

Depuis la racine du dépôt, avec Python 3.10 :

```powershell
python -m pip install -r requirements-q5.txt
python src/q5_bar.py
python src/diagnostic_q5.py
python -m unittest discover -s tests -p "test_q5*.py" -v
```

Les résultats sont enregistrés dans `resultats/` et le graphique dans `figures/`. Le notebook `notebooks/Q5_consommation_bar.ipynb` nécessite Jupyter. Les fichiers CSV d'origine ne sont pas modifiés. La fiche `FICHE_Q5.md` reprend les points à connaître pour l'oral.
