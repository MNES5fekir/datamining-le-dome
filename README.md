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
| + genre et les 6 jours | 0,58 |
| notoriété + capacité + prix + samedi | 0,62 |

Un R² négatif veut dire que le modèle fait moins bien que de donner la moyenne à tout le monde. Le jour pris en entier (6 colonnes, une par jour) ne prédit rien et n'améliore pas le modèle. Au début on s'est arrêté là et on avait conclu que le jour ne comptait pas, mais c'était une erreur : avec seulement 92 événements, les jours qui ne servent à rien cachent celui qui compte. Quand on teste uniquement « samedi ou pas », le score passe de 0,57 à 0,62. Les autres jours, eux, n'apportent toujours rien.

Avant de faire confiance au résultat, on a vérifié plusieurs choses. D'abord, l'effet du samedi ne vient pas des artistes : ceux du samedi ne sont pas plus connus que les autres (notoriété moyenne 45 contre 42) et la taille de salle est la même. Ensuite, les trois soirées à 0 billet tombaient toutes un samedi, et si on les avait gardées le samedi aurait paru moins bon qu'il ne l'est. Enfin, on a testé le samedi avec la colonne `jour_semaine` et avec le jour recalculé depuis la date. Seule la colonne `jour_semaine` montre l'effet, ce qui laisse penser que c'est plutôt la date qui est fausse dans le fichier. Les résidus du modèle retenu ne montrent pas de forme particulière.

Dans le modèle retenu (notoriété, capacité, prix et samedi), 10 points de notoriété en plus donnent environ 3,8 points de remplissage. 1 000 places de plus font baisser le remplissage d'environ 3,2 points. Un samedi ajoute environ 10 points de remplissage, soit à peu près 950 billets en moyenne.

Pour nous, les deux camps ont chacun une part de raison, mais pas à égalité. Le remplissage dépend d'abord de l'artiste et de la taille de salle choisie. Côté jour, seul le samedi compte, et il ajoute à peu près 950 billets. Le mardi, le mercredi ou le dimanche ne font pas de différence entre eux. Il faut quand même rester prudent, parce que la colonne du jour n'est pas cohérente avec la date et qu'on parle de liens entre variables, pas forcément de causes.

Ce qu'on conseille au Dôme, c'est d'abord de choisir la taille de salle en fonction de la notoriété de l'artiste. Pour un artiste peu connu en semaine, le modèle prévoit plus de billets en 9 800 places qu'en 15 800 places (environ 4 300 contre 3 900 pour une notoriété de 10), avec une salle bien plus pleine. Ensuite, comme les samedis sont limités dans la saison, il vaut mieux les réserver aux soirées en grande configuration : 10 points de remplissage en plus, c'est environ 1 650 billets sur 15 800 places, contre seulement 650 sur 6 500 places. Les petits formats peuvent passer en semaine sans perdre grand-chose.
