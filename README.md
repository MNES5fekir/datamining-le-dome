# Datamining — Sujet 8 : Le Dôme

Projet de fin de module (Datamining, B3). Le Dôme est une salle de spectacle qui veut arrêter de piloter à l'intuition : remplissage, prix, prévision des ventes, bar, types de public et flux d'arrivée.

## Lancer le code

Toutes les commandes se lancent depuis la racine du dépôt :

```
pip install -r requirements.txt
python src/nettoyage.py
python src/q1_remplissage.py
```

Les graphiques sont enregistrés dans `figures/`.

## Organisation du dépôt

- `data/` : les deux fichiers fournis, non modifiés.
- `src/nettoyage.py` : chargement et nettoyage, avec chaque décision écrite en commentaire.
- `src/q1_remplissage.py` : question 1.
- `figures/` : graphiques utilisés dans les slides.

## Qualité des données — fichier événements

Le fichier compte 98 lignes. Voici ce que nous avons trouvé et ce que nous en avons fait.

| Problème | Décision |
|---|---|
| EV331 et EV340 en double | Écartés : on garde une seule copie, il reste 96 événements. |
| `billets_vendus` = 0 pour EV303, EV355, EV374 alors que des billets existent pour ces soirées | Corrigés en valeur manquante : 0 est impossible ici. |
| `notoriete_artiste` manquante (EV303, EV362) | Signalée, lignes écartées seulement quand la notoriété est utilisée. |
| `notoriete_artiste` = 100 pour 9 événements | Signalée et gardée : l'échelle est plafonnée, l'effet en haut d'échelle est sans doute sous-estimé. |
| `prix_moyen_eur` bloqué vers 18 € (EV316, EV320, EV329) | Signalé et gardé : valeur plancher probable, à surveiller pour la question 2. |
| `jour_semaine` ne correspond à la date que pour 17,7 % des événements | Signalé : on ne sait pas quelle colonne est fausse, on teste donc les deux. |
| Somme des billets vendus ≈ 532 000 alors que le sujet annonce 180 000 entrées par saison | Signalé : la définition de la colonne est à confirmer avec Le Dôme. |

## Question 1 — Qu'est-ce qui fait vraiment le remplissage ?

**Ce qu'on a compris de la question.** La programmation pense que tout dépend de l'artiste, l'exploitation que tout dépend du jour. On mesure le remplissage par le taux `billets_vendus / capacite` plutôt que par le nombre de billets, car les trois configurations de salle (6 500, 9 800 et 15 800 places) ne sont pas comparables en nombre brut. On travaille sur 92 événements (ceux où le remplissage et la notoriété sont connus).

**Méthode.** D'abord une exploration : le remplissage moyen par tranche de notoriété, par jour, par capacité et par genre. Ensuite une régression linéaire multivariée, parce qu'une variable regardée seule peut en cacher une autre et qu'un coefficient n'a de sens qu'en présence des autres variables. Pour comparer les variables, on ne regarde pas le R² sur les données d'apprentissage (qui monte dès qu'on ajoute une colonne, même inutile) mais le R² en validation croisée sur 5 paquets, c'est-à-dire sur des événements que le modèle n'a pas vus. Avec seulement 92 lignes, un seul découpage apprentissage/test serait trop dépendant du hasard. Les colonnes texte (genre, jour) sont transformées en colonnes 0/1.

**Ce qu'on a vérifié avant de faire confiance au résultat.** Les doublons et les ventes à 0 ont été retirés avant le calcul : les trois ventes à 0 étaient toutes un samedi et faisaient baisser le samedi à tort. Comme la colonne du jour est douteuse, on a testé le jour tel qu'il est saisi et le jour recalculé depuis la date : aucun des deux n'apporte quoi que ce soit. Enfin, les résidus du modèle retenu ne montrent pas de forme particulière.

**Résultats.**

| Ce qu'on utilise pour prédire le remplissage | R² en validation croisée |
|---|---|
| Notoriété seule | 0,20 |
| Capacité seule | 0,15 |
| Jour seul (saisi ou recalculé) | négatif : pire que la moyenne |
| Genre seul | négatif |
| Notoriété + capacité | 0,55 |
| Notoriété + capacité + prix | 0,57 |
| + genre + jour | 0,58 : rien de plus |

- Le remplissage passe de 45 % pour les artistes les moins connus (notoriété < 20) à 77 % pour les plus connus (≥ 80).
- À lui seul, le jour ne prédit rien sur des événements nouveaux. Le samedi est un peu au-dessus (66 % contre 47 à 59 % les autres jours), mais une fois la notoriété et la salle prises en compte, ajouter le jour n'améliore pas la prévision.
- Dans le modèle retenu : +10 points de notoriété = +3,9 points de remplissage, soit environ 380 billets en salle de 9 800 places. +1 000 places de capacité = −3,2 points de remplissage.

**Conclusion.** Ni l'un ni l'autre n'a entièrement raison, mais c'est la programmation qui est la plus proche : le remplissage dépend d'abord de l'artiste (notoriété) et de la taille de salle choisie. Le jour n'a pas d'effet mesurable dans ces données. Ce résultat est à nuancer, car la colonne du jour est incohérente avec la date et doit être vérifiée par Le Dôme. Il s'agit de corrélations, pas forcément de causes.

**Recommandation.** Choisir la configuration de salle selon la notoriété de l'artiste, plutôt que de se battre pour un créneau le samedi. Pour un artiste peu connu (notoriété ≈ 10–30), le modèle prévoit presque autant de billets en 9 800 places qu'en 15 800 places (environ 4 700 contre 4 500, puis 5 400 contre 5 700), avec une salle remplie à 50–55 % au lieu de 30–35 %. La grande configuration ne se justifie qu'à partir d'une notoriété d'environ 50.
