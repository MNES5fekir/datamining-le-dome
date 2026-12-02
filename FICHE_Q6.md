# Comprendre et défendre la question 6

**Que représente le score ?** Avec cinq voisins et un vote uniforme, 0,8 signifie que quatre voisins ont consommé. Ce n'est pas une garantie de consommation ni une probabilité validée comme calibrée.

**Pourquoi classer par événement ?** La limite porte sur chaque soirée. Un classement global mélangerait les soirées. On trie les scores décroissants et on départage les égalités par identifiant, une règle technique arbitraire.

**Pourquoi un quota de trois ?** Les événements observés sont trop petits pour que la limite réelle de 3 000 départage les billets. Trois est une simulation pédagogique, pas le quota commercial.

**Que montrent les chiffres ?** Sur 57 billets du test sélectionnés avec ce quota réduit, 49 ont consommé ; un ordre arbitraire en sélectionne 50 et un tirage uniforme en attend 51,17 en moyenne. Ce résultat ne démontre aucun avantage du KNN et ne permet pas de le valider pour le commerce.

**Pourquoi l'espérance est-elle décimale ?** C'est la moyenne théorique de tirages possibles. Pour chaque événement, elle vaut `min(quota, nombre de billets) × consommateurs / nombre de billets`, puis on additionne.

**Pourquoi tant d'égalités ?** Le score progresse par pas de 0,2 avec cinq voisins. Dix-huit des 19 événements testés ont une égalité à la frontière du quota de trois.

**Peut-on déduire un gain de l'offre ?** Non. Un spectateur aurait pu consommer sans offre. Comparer un groupe avec offre à un groupe témoin comparable permettrait d'étudier l'effet de la promotion.

**Limites ?** Petit échantillon, test déjà observé, classement par billet plutôt que personne, données d'achat à confirmer, séparation non chronologique, scores non calibrés et incertitude sur la représentativité.
