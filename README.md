# Datamining - Sujet 8 : Le Dôme

Projet de fin de module de datamining (B3). On a choisi le sujet du Dôme, une salle de spectacle qui veut mieux comprendre ses ventes, son bar et ses spectateurs au lieu de tout décider au feeling.

## Comment lancer le code

Il faut se placer à la racine du dépôt puis lancer :

```
pip install -r requirements.txt
python src/nettoyage.py
python src/q1_remplissage.py
python src/q7_segments.py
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

## Nettoyage du fichier des billets

Le fichier des billets a 820 lignes. Voici ce qu'on a trouvé et décidé, tout est dans `charger_billets()` de `src/nettoyage.py`.

- 120 billets sont présents deux fois à l'identique. On supprime les copies, il reste 700 billets.
- L'âge 12 revient 36 fois, alors que 13, 14, 15 ou 16 ans n'apparaissent que 3 à 7 fois. En plus, ces « enfants » dépensent plus au bar que les adultes, parfois 30 € en loge. On pense que 12 est la valeur mise par défaut quand l'âge est inconnu, donc on la remplace par une valeur manquante.
- Trois billets sont payés 0 €. Ce sont sûrement des invitations : on les garde mais on met leur prix en manquant pour ne pas faire baisser les moyennes.
- La dépense au bar manque pour 14 billets. On la laisse manquante, parce que ne pas savoir ce n'est pas la même chose que 0 €.
- 30 spectateurs arrivent après le début (jusqu'à 20 minutes). C'est plausible, on les garde.

## Question 7 : combien de types de public, et lesquels ?

Aujourd'hui le Dôme traite tous ses spectateurs pareil. La question est de savoir s'il y a en fait plusieurs publics, combien, et à quoi ils ressemblent, avec des noms qu'un directeur peut reprendre en comité. Personne ne nous donne la bonne réponse à l'avance : c'est un problème non supervisé, il faut regrouper les spectateurs qui se ressemblent. Le code est dans `src/q7_segments.py`.

On décrit chaque spectateur par six comportements : son âge, le prix payé, combien de jours avant il a acheté, ce qu'il a dépensé au bar, combien de minutes avant le début il est arrivé, et s'il était déjà venu (1 ou 0). On écarte les 17 billets dont on ne connaît pas le prix ou la dépense au bar, et on remplace les âges manquants par l'âge médian (35 ans) pour ne pas perdre ces spectateurs pour une seule information. Il reste 683 spectateurs.

On a volontairement laissé de côté « revient la saison suivante », parce que c'est justement ce qu'on compare entre les groupes en Q8. Si on s'en servait pour faire les groupes, on trouverait forcément des groupes qui reviennent plus ou moins, et ça ne prouverait rien.

On a utilisé le k-means : nos six variables sont des nombres, et il donne pour chaque groupe un spectateur « moyen » facile à décrire et à nommer. On a aussi essayé DBSCAN (voir plus bas), mais il convient moins bien à cette question. Avant le k-means, on a standardisé les variables (moyenne 0, écart-type 1) : le k-means calcule des distances, et sans ça le délai d'achat, qui va jusqu'à 187 jours, aurait écrasé le « déjà venu » qui vaut 0 ou 1.

Pour le nombre de groupes, on a testé de 2 à 10. La courbe du coude n'a pas de cassure nette, donc on s'est surtout servi de la silhouette, qui dit si chaque spectateur est bien rangé dans son groupe plutôt que dans le voisin.

| Nombre de groupes | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0,19 | 0,21 | 0,20 | 0,19 | 0,18 |

La silhouette est la meilleure à 3 groupes et presque aussi bonne à 4. À 3 groupes on retrouve les habitués, les nouveaux et les loges. Le 4e groupe ajoute des gens qui achètent environ 3 mois à l'avance : c'est un vrai public, avec une action possible derrière (l'avant-première). On a donc gardé 4 groupes.

Avant de faire confiance au résultat, on a relancé le k-means avec 10 points de départ différents : on retrouve presque exactement les mêmes groupes (indice de Rand ajusté de 0,94, où 1 veut dire identique). Sans l'heure d'arrivée, qui change peu d'un spectateur à l'autre, les groupes restent quasiment les mêmes (0,93). Par contre une silhouette autour de 0,2 veut dire que les groupes se chevauchent : ce sont des tendances, pas des cases bien séparées.

On a aussi vérifié si DBSCAN, l'autre méthode de regroupement vue en cours, faisait mieux, sur exactement les mêmes données. DBSCAN regroupe les zones où les spectateurs sont très proches et met à part, dans le « bruit », ceux qui ne sont dans aucune zone dense. Son résultat dépend surtout du réglage `eps`, la distance en dessous de laquelle deux spectateurs sont voisins. On l'a fait varier autour des valeurs suggérées par les données (la distance médiane au 12e voisin est de 1,3) :

| eps | Groupes trouvés | Spectateurs dans aucun groupe |
|---|---|---|
| 1,0 | 2 | 443 |
| 1,2 | 2 | 210 |
| 1,4 | 3 | 98 |
| 1,6 | 3 | 58 |
| 1,8 | 3 | 31 |
| 2,0 | 2 | 16 |

DBSCAN ne trouve que 2 ou 3 groupes, qui séparent surtout les déjà venus des nouveaux. Les acheteurs en avance n'apparaissent jamais, et les loges ressortent au mieux en un petit groupe de 10 à 25 personnes. Surtout, il laisse entre 16 et 443 spectateurs dans aucun groupe selon le réglage, et le résultat change beaucoup d'un réglage à l'autre. Comme le Dôme veut une action pour chaque spectateur, et que nos publics se chevauchent au lieu de former des paquets bien séparés, on garde le k-means, qui range tout le monde et donne des groupes stables. DBSCAN reste utile pour la Q9, où l'on cherche justement les comportements qui sortent de l'ordinaire.

| Public | Part du public | Ce qui le distingue |
|---|---|---|
| Habitués | 34 % | Tous déjà venus, et 80 % reviennent la saison suivante |
| Nouveaux venus | 43 % | Jamais venus, seulement 43 % reviennent, c'est le plus gros public |
| Anticipateurs | 16 % | Achètent 98 jours avant en moyenne, contre 31 jours pour les autres |
| Loges premium | 7 % | Presque tous en loge, 27 € au bar, soit 5 fois plus que les autres |

L'âge, le prix payé et l'heure d'arrivée bougent très peu d'un groupe à l'autre. Ce qui sépare vraiment les publics, c'est le fait d'être déjà venu, le moment de l'achat et la loge. Pour le Dôme, ça veut dire que traiter tout le monde pareil fait passer à côté de quatre publics qui n'ont pas les mêmes besoins : la Q8 propose une action pour chacun.
