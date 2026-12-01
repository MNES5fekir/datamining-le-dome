# Comprendre et défendre la question 5

Le problème est une classification : 1 signifie que la consommation au bar est positive, 0 qu'elle est nulle. Une consommation manquante n'est pas transformée en zéro. Le montant exact n'est pas prédit.

Le modèle utilise les k voisins les plus proches après standardisation des nombres et encodage des catégories. Pour k = 5, il faut au moins trois voisins non-consommateurs pour prédire 0. Le score pour la classe 1 est la fraction de voisins consommateurs ; ce n'est pas une probabilité dont la calibration est démontrée.

Sur les événements d'entraînement, 459 billets sont des consommateurs et 53 des non-consommateurs. Neuf valeurs de k sont comparées en validation croisée par événement. Pour k = 5, l'exactitude équilibrée moyenne est de 52,68 %, avec un écart-type de 2,65 points entre plis ; ce dernier n'est pas un intervalle de confiance.

Dans le test historique : vrais positifs 155, faux positifs 19, vrais négatifs 0 et faux négatifs 0. Le rappel des consommateurs est de 100 % et celui des non-consommateurs de 0 %. La précision des non-consommateurs est non définie, puisqu'aucun billet n'est prédit dans cette classe. L'exactitude de 89,08 % est trompeuse car une prédiction systématique de la classe majoritaire obtient le même résultat.

**Pourquoi standardiser ?** Pour empêcher les grandes échelles numériques de dominer mécaniquement la distance. Dans les essais sur l'entraînement, la même configuration sans standardisation numérique atteint 49,67 % d'exactitude équilibrée moyenne, contre 52,68 % pour la référence. Cela ne démontre pas à lui seul une amélioration généralisable.

**Pourquoi un pipeline ?** Les moyennes, écarts-types et catégories sont appris uniquement dans le pli d'entraînement. Cela évite de transmettre de l'information depuis les plis de validation.

**Pourquoi séparer les événements ?** Les billets d'une même soirée peuvent se ressembler. La séparation limite ce risque, mais elle n'est pas chronologique. Les consommations d'entraînement doivent être connues avant l'achat à prédire pour un usage réel.

**Pourquoi ne pas ajouter l'âge ou la notoriété ?** Leur disponibilité à l'achat est incertaine ; des essais exploratoires sur l'entraînement ne dépassent pas la référence. Les médianes de ces essais sont apprises dans chaque pli.

Le cours `KNN.pdf`, pages 13, 16–17 et 21, décrit standardisation, pipeline, choix de k et scores ; `KNN_TP.pdf`, pages 3–4, présente la séparation et le danger de l'exactitude pour une classe majoritaire.
