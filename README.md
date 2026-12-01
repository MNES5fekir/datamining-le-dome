# Datamining - Sujet 8 : Le Dôme

Projet de fin de module de datamining (B3). On a choisi le sujet du Dôme, une salle de spectacle qui veut mieux comprendre ses ventes, son bar et ses spectateurs au lieu de tout décider au feeling.

## Comment lancer le code

Il faut se placer à la racine du dépôt puis lancer :

```
pip install -r requirements.txt
python src/nettoyage.py
python src/q1_remplissage.py
```

Les graphiques sont enregistrés dans le dossier `figures/`. Les fichiers de départ sont dans `data/` et on ne les modifie jamais, tout le nettoyage se fait dans `src/nettoyage.py`.

## Nettoyage du fichier des événements

Le fichier des événements a 98 lignes mais il n'est pas propre. On a noté chaque problème et ce qu'on a décidé d'en faire.

- EV331 et EV340 sont présents deux fois à l'identique. On supprime la copie, il reste donc 96 événements.
- Trois soirées (EV303, EV355 et EV374) ont 0 billet vendu, alors que le fichier des billets contient des ventes pour elles. Le 0 n'est donc pas possible, on le remplace par une valeur manquante.
- La notoriété de l'artiste manque pour EV303 et EV362. On ne l'invente pas, on laisse juste ces lignes de côté quand on a besoin de la notoriété.
- Neuf artistes ont une notoriété de 100 pile. On pense que l'échelle est bloquée à 100, on garde ces lignes mais l'effet de la notoriété en haut de l'échelle est sûrement un peu sous-estimé.
- Trois événements ont un prix moyen bloqué autour de 18 € alors que certains billets sont vendus trois fois plus cher. On les garde mais on les surveillera pour la question sur le prix.
- La colonne `jour_semaine` ne colle avec la date que dans 17,7 % des cas. On ne sait pas laquelle des deux est fausse, donc pour la question 1 on a testé les deux.
- En additionnant les billets vendus on trouve environ 532 000 billets, alors que le sujet parle de 180 000 entrées par saison. On n'a pas d'explication, il faudra demander au Dôme ce que compte vraiment cette colonne.

## Question 1 : qu'est-ce qui fait le remplissage ?

La programmation pense que tout dépend de l'artiste, l'exploitation pense que tout dépend du jour. Pour les départager, on a regardé le taux de remplissage (billets vendus divisés par la capacité) plutôt que le nombre de billets, parce que la salle existe en trois tailles (6 500, 9 800 et 15 800 places) et qu'on ne peut pas comparer 5 000 billets dans une petite salle et dans une grande. Après nettoyage il nous reste 92 événements utilisables.

On a d'abord calculé le remplissage moyen par groupe : par tranche de notoriété, par jour, par taille de salle et par genre. C'est simple et ça donne déjà une bonne idée. Le remplissage passe de 45 % pour les artistes les moins connus à 77 % pour les plus connus. Il passe aussi de 75 % dans la petite configuration à 45 % dans la grande. Par jour les écarts sont plus petits : le samedi monte à 66 % et les autres jours tournent entre 47 et 59 %.

Le problème c'est qu'en regardant les variables une par une on peut se faire avoir, par exemple si les gros artistes passaient surtout le samedi. On a donc fait une régression linéaire avec plusieurs variables en même temps. Pour savoir si une variable sert vraiment, on n'a pas regardé le R² sur les données d'entraînement, parce qu'il augmente dès qu'on ajoute une colonne même inutile. On a utilisé une validation croisée en 5 paquets : le modèle est testé sur des événements qu'il n'a pas vus. Avec seulement 92 lignes, un seul découpage entraînement/test aurait trop dépendu du hasard. Le genre et le jour étant du texte, on les a transformés en colonnes 0/1 avec `get_dummies`.

| Variables utilisées | R² en validation croisée |
|---|---|
| notoriété seule | 0,20 |
| capacité seule | 0,15 |
| jour seul | négatif |
| genre seul | négatif |
| notoriété + capacité | 0,55 |
| notoriété + capacité + prix | 0,57 |
| tout, avec genre et jour | 0,58 |

Un R² négatif veut dire que le modèle fait moins bien que de donner la moyenne à tout le monde. Le jour tout seul ne prédit donc rien, que ce soit avec la colonne `jour_semaine` ou avec le jour recalculé depuis la date. Et quand on l'ajoute à la notoriété et à la capacité, le score ne bouge pas. Le samedi a l'air meilleur au premier abord, mais en fait ça s'explique par les artistes et les salles programmés ce jour-là.

Avant de faire confiance au résultat, on a vérifié plusieurs choses. Les trois soirées à 0 billet tombaient toutes un samedi : si on les avait gardées, le samedi aurait paru moins bon qu'il ne l'est. On a aussi testé les deux versions du jour puisque la colonne n'est pas fiable, et on a tracé les résidus du modèle, qui ne montrent pas de forme particulière.

Dans le modèle retenu (notoriété, capacité et prix), 10 points de notoriété en plus donnent environ 3,9 points de remplissage, soit à peu près 380 billets dans la salle de 9 800 places. À l'inverse, 1 000 places de plus font baisser le remplissage d'environ 3,2 points.

Pour nous, c'est la programmation qui a le plus raison : le remplissage dépend surtout de l'artiste et de la taille de salle choisie, et le jour ne change presque rien. Il faut quand même rester prudent, parce que la colonne du jour n'est pas cohérente avec la date et qu'on parle ici de liens entre variables, pas forcément de causes.

Ce qu'on conseille au Dôme, c'est de choisir la taille de salle en fonction de la notoriété de l'artiste plutôt que de chercher à tout prix un samedi. Pour un artiste peu connu (notoriété entre 10 et 30), le modèle prévoit à peu près autant de billets en 9 800 places qu'en 15 800 places (environ 4 700 contre 4 500, puis 5 400 contre 5 700), mais avec une salle remplie autour de 50 % au lieu de 30 à 35 %. La grande configuration ne vaut le coup qu'à partir d'une notoriété d'environ 50.
