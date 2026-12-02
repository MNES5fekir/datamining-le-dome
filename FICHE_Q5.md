# Question 5 — points à retenir pour l'oral

## Quelle question cherche-t-on à résoudre ?

On veut savoir si un spectateur consommera au bar. La cible vaut 1 si la consommation est positive et 0 si elle est nulle. Quand elle est inconnue, on ne l'invente pas : le billet est exclu de l'entraînement et du test. C'est une classification, pas une prédiction du montant dépensé.

## Pourquoi utiliser KNN ?

KNN classe un billet à partir des billets les plus proches de lui. Ici, on compare les billets selon le prix, le délai d'achat, la capacité, la zone, le genre et le fait d'être déjà venu. Il faut encore confirmer que ces informations sont disponibles au moment de l'achat.

On a comparé plusieurs valeurs de k sur les données d'entraînement. Avec k = 5, l'exactitude équilibrée moyenne est de 52,68 % sur les cinq plis, avec un écart-type de 2,65 points. Cet écart-type décrit les différences entre plis ; ce n'est pas un intervalle de confiance.

## Pourquoi préparer les variables ?

Le prix, le délai et la capacité ne sont pas sur les mêmes échelles. On les standardise pour éviter qu'une grande valeur numérique domine la distance. Dans nos essais sur l'entraînement, l'exactitude équilibrée moyenne passe de 49,67 % sans standardisation numérique à 52,68 % avec la référence standardisée. Ce résultat ne garantit pas une amélioration sur de nouvelles données.

Les zones et les genres sont des catégories : on les encode en colonnes distinctes, sans leur attribuer un ordre artificiel. Le pipeline apprend la standardisation et l'encodage sur chaque partie d'entraînement, pas sur la partie utilisée pour la validation.

## Pourquoi séparer les événements ?

Les billets d'une même soirée peuvent se ressembler. On garde donc les événements du test à l'écart de l'entraînement. La validation croisée suit le même principe. Cette séparation n'est toutefois pas chronologique : avant une utilisation réelle, il faudrait s'assurer que les consommations d'entraînement étaient connues au moment de chaque achat à prédire.

## Que faut-il dire sur le résultat ?

Sur les 174 billets du test, le modèle prédit toujours « consommateur » : 155 billets ont effectivement consommé et 19 n'ont pas consommé. Ce sont respectivement 155 vrais positifs et 19 faux positifs ; il n'y a ni vrai négatif ni faux négatif dans ce test.

L'exactitude est de 89,08 %, mais elle est trompeuse : prédire « consommateur » pour tous donne le même résultat. Le rappel des non-consommateurs est de 0 %. Leur précision est non définie, puisqu'aucun billet n'est prédit dans cette classe. L'exactitude équilibrée est de 50 %.

Le modèle ne montre donc pas de gain sur ce test. Il faut davantage de données et un nouveau test, chronologique, avant de l'utiliser pour organiser le bar. Le test actuel a déjà été observé : il ne peut pas servir de nouveau test indépendant pour sélectionner une autre version.

## Peut-on ajouter l'âge ou la notoriété ?

On les a essayés sur l'entraînement, mais aucune de ces variantes ne dépasse la référence sur les plis comparés. Leur disponibilité à l'achat n'est pas établie et certaines valeurs manquent. Pour ces essais seulement, les valeurs manquantes sont remplacées par une médiane calculée dans chaque pli.

Le cours `KNN.pdf`, pages 13, 16–17 et 21, présente la standardisation, le choix de k, le pipeline et les scores. Le `KNN_TP.pdf`, pages 3–4, traite de la séparation des données et de la comparaison à la classe majoritaire.
