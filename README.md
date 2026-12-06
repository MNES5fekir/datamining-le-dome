# Datamining - Sujet 8 : Le Dôme

Projet de fin de module de datamining (B3). On a choisi le sujet du Dôme, une salle de spectacle qui veut mieux comprendre ses ventes, son bar et ses spectateurs au lieu de tout décider au feeling.

## Comment lancer le code

Il faut se placer à la racine du dépôt puis lancer :

```
pip install -r requirements.txt
python src/nettoyage.py
python src/q1_remplissage.py
python src/q2_prix.py
python src/q3_prevision.py
python src/q7_segments.py
python src/q8_leviers.py
```

Les graphiques sont enregistrés dans le dossier `figures/`. Les fichiers de départ sont dans `data/` et on ne les modifie jamais, tout le nettoyage se fait dans `src/nettoyage.py`. Quand on le lance seul, il écrit les deux fichiers nettoyés dans `data/propre/` (dossier non versionné, il se recrée à chaque fois). Le fichier `src/modele_ventes.py` contient les fonctions de la question 3 qui pourront resservir pour les autres questions sur les ventes.

## Nettoyage du fichier des événements

Le fichier des événements a 98 lignes mais il n'est pas propre. On a noté chaque problème et ce qu'on a décidé d'en faire.

- EV331 et EV340 sont présents deux fois à l'identique. On supprime la copie, il reste donc 96 événements.
- Trois soirées (EV303, EV355 et EV374) ont 0 billet vendu, alors que le fichier des billets contient des ventes pour elles. Le 0 n'est donc pas possible, on le remplace par une valeur manquante.
- La notoriété de l'artiste manque pour EV303 et EV362. On ne l'invente pas, on laisse juste ces lignes de côté quand on a besoin de la notoriété.
- Neuf artistes ont une notoriété de 100 pile. On pense que l'échelle est bloquée à 100, on garde ces lignes mais l'effet de la notoriété en haut de l'échelle est sûrement un peu sous-estimé.
- Trois événements ont un prix moyen bloqué autour de 18 € alors que certains billets sont vendus trois fois plus cher. On les garde mais on les surveillera pour la question sur le prix.
- La colonne `jour_semaine` ne colle avec la date que dans 17,7 % des cas. On ne sait pas laquelle des deux est fausse, donc pour la question 1 on a testé les deux.
- En additionnant les billets vendus on trouve environ 532 000 billets, alors que le sujet parle de 180 000 entrées par saison. On n'a pas d'explication, il faudra demander au Dôme ce que compte vraiment cette colonne.

## Nettoyage du fichier des billets

Le fichier des billets a 820 lignes. Il faut savoir que c'est un échantillon : on a à peu près 8 billets par soirée (entre 2 et 16) alors que chaque soirée en vend plus de 5 000. Quand on l'utilise, on raisonne donc en pourcentages et pas en nombre de billets.

- 120 lignes sont la copie exacte d'une autre ligne, avec le même `billet_id`. Un billet ne peut pas être vendu deux fois, donc on supprime les copies et il reste 700 billets.
- Tous les événements des billets existent bien dans le fichier des événements, on a vérifié.
- Trois billets ont été payés 0 €. On pense que ce sont des invitations : on les garde parce que ce sont quand même des spectateurs, mais on ne les compte pas quand on travaille sur les prix.
- 26 billets coûtent exactement 12 € et aucun billet n'est vendu entre 0 et 12 €. On pense que c'est un tarif réduit, donc un vrai prix, on le garde.
- 36 spectateurs ont 12 ans pile, alors qu'il n'y en a que 7 à 13 ans. Et ces « 12 ans » achètent des loges ou des billets à 174 €. On pense que 12 est la valeur mise par défaut dans le formulaire, donc on la remplace par une valeur manquante. Au total il manque 50 âges.
- La consommation au bar manque pour 14 billets. On ne la remplace pas par 0, parce que ne pas avoir l'information ce n'est pas la même chose que ne rien consommer (il y a 72 vrais 0 €).
- En loge, la consommation au bar est de 28 € en moyenne et jamais en dessous de 18 €, contre 5 à 6 € ailleurs. Ce n'est sûrement pas la même chose qui est mesurée (forfait de loge ou consommation de toute la loge). On le note pour les questions sur le bar.
- 30 spectateurs ont une arrivée négative. La colonne compte les minutes avant le début, donc un nombre négatif veut dire qu'ils sont arrivés en retard. On les garde. Quatre sont à -20 pile et personne en dessous, on pense que le système bloque les retards à 20 minutes.
- Les positions `x_salle_m` et `y_salle_m` sont en mètres depuis le centre de la salle. Chaque zone forme bien un anneau (fosse au centre, puis loges, gradin bas, gradin haut) et aucun billet n'est en dehors de l'anneau de sa zone, donc rien à corriger.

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

## Question 2 : une hausse de 10 % du prix ne changerait rien aux ventes ?

Quelqu'un au Dôme pense qu'on pourrait monter le prix moyen de 10 % sans perdre de ventes. On a voulu voir si les données vont dans ce sens. On travaille sur les mêmes 92 événements que pour la question 1.

Si on regarde le prix tout seul, il y a une corrélation de -0,24 avec les billets vendus. Mais ça ne suffit pas pour conclure, parce qu'un prix peut être lié à autre chose, par exemple un artiste connu qu'on vend plus cher et qui remplit quand même. On a donc repris le modèle de la question 1 (notoriété, capacité et samedi) et on y a ajouté le prix. Comme ça, le coefficient du prix se lit « à artiste, salle et jour égaux ». En pratique le prix est très peu lié aux autres variables (corrélation de -0,11 avec la notoriété), donc ce risque de mélange reste limité.

Dans ce modèle, chaque euro de plus sur le prix moyen fait perdre environ 11 billets par soirée. Le prix améliore aussi un peu la prévision en validation croisée (R² de 0,68 sans le prix et 0,69 avec), donc ce n'est pas juste du bruit.

On a ensuite vérifié que ce chiffre tenait. On a refait le modèle sur 100 sous-échantillons différents (les paquets d'apprentissage de 20 validations croisées) : le coefficient varie entre -16 et -7 billets par euro, mais il reste toujours négatif. On l'a aussi recalculé sans les 3 événements dont le prix est bloqué à 18 € (on trouve -10,9) et en ajoutant le genre, puisque le sport est beaucoup moins cher que le reste (on trouve -11,1). Le résultat ne bouge quasiment pas.

Enfin on a simulé une hausse de 10 % sur chaque soirée de la saison. Pour 4 événements le nouveau prix dépasserait le prix le plus élevé observé (137 €), donc pour eux le modèle extrapole un peu.

| | Résultat de la simulation |
|---|---|
| Billets vendus sur la saison | -7 150 environ (-1,4 %), fourchette de -0,9 % à -2,0 % |
| Billets perdus par soirée | 78 en moyenne, de 40 sous 50 € à 125 au-dessus de 100 € |
| Chiffre d'affaires billetterie | +8,2 % |
| Manque à gagner au bar | environ 40 000 € (5,61 € de conso moyenne hors loge) |

Donc la phrase « ça ne changerait rien aux ventes » est fausse au sens strict : on perdrait des billets, et ce n'est pas un hasard puisque l'effet est toujours négatif quel que soit l'échantillon. Par contre la perte est petite, autour de 1,4 % des billets, et elle est largement compensée par la hausse du prix : la recette billetterie monte d'environ 8 %. Ce que perd le bar est très faible à côté. Il faut quand même garder en tête que ce sont des données observées : le Dôme n'a jamais vraiment testé une hausse de prix sur un même spectacle, et le modèle suppose que chaque euro fait perdre autant de billets quel que soit le prix de départ.

Ce qu'on conseille, c'est de faire la hausse mais pas partout de la même façon. Sur les soirées à moins de 75 € la perte est faible (40 à 70 billets par soirée) et la hausse rapporte presque sans risque. Sur les soirées déjà au-dessus de 100 €, la perte est plus forte (125 billets en moyenne) et on sort des prix déjà pratiqués, donc on ferait plutôt une hausse plus petite. On propose aussi de commencer par quelques soirées test pour mesurer le vrai effet avant de l'appliquer à toute la saison.

## Question 3 : combien de billets annoncer trois mois avant ?

Ici la direction veut un nombre de billets à annoncer au producteur trois mois avant la date, et une prévision sérieuse, donc avec une marge d'erreur. On prédit un nombre et on connaît la réponse pour 92 soirées passées : c'est une régression.

La première chose qu'on a regardée, c'est ce qu'on sait vraiment trois mois avant. Dans le fichier des billets, seulement 8 % des billets sont achetés 90 jours ou plus avant la date (la moitié des gens achètent moins de 34 jours avant). On ne peut donc pas se servir des premières ventes : à ce moment-là il n'y en a presque pas. On utilise seulement ce qui est connu dès l'annonce : la notoriété de l'artiste, la taille de salle, le prix moyen, le jour et le genre. Le taux de remplissage ou le fichier des billets seraient de la triche, le modèle lirait la réponse (fuite de données).

Pour choisir le modèle, on a comparé plusieurs versions sur des soirées qu'elles n'avaient pas vues, avec une validation croisée en 5 paquets. Comme on n'a que 92 lignes, on l'a refaite 20 fois avec des découpages différents et on donne la moyenne et l'écart-type. On mesure surtout l'erreur moyenne en billets (MAE), parce que c'est ce qui parle le plus à un directeur, et on compare toujours au modèle le plus bête, qui donne la moyenne de la saison à tout le monde.

| Modèle, testé sur des soirées non vues | Erreur moyenne (billets) | RMSE | R² |
|---|---|---|---|
| donner la moyenne à tout le monde | 1 389 ± 14 | 1 801 | -0,03 |
| modèle de la Q1 (taux de remplissage x capacité) | 940 ± 18 | 1 183 | 0,55 |
| billets ~ notoriété + capacité | 846 ± 10 | 1 046 | 0,65 |
| + prix | 802 ± 12 | 1 005 | 0,68 |
| + les 6 jours en colonnes | 780 ± 20 | 958 | 0,71 |
| **+ seulement « samedi oui/non »** | **746 ± 15** | **911** | **0,74** |
| + samedi + les 6 genres | 744 ± 22 | 926 | 0,73 |
| kNN avec k = 5, colonnes standardisées | 865 ± 25 | 1 091 | 0,62 |

Plusieurs choses ressortent de ce tableau. Prédire directement le nombre de billets marche mieux que de passer par le taux de remplissage de la Q1. Le jour sert finalement à quelque chose : mis en 6 colonnes il apporte peu, parce qu'avec 92 soirées le modèle apprend surtout le hasard de chaque jour, mais résumé en une seule colonne « samedi » il fait gagner 56 billets d'erreur. On retrouve ce qu'on a vu en Q1 : à artiste et salle égaux, le samedi rapporte bien des billets en plus. Le genre n'aide pas en moyenne. Enfin le kNN fait moins bien que la droite, alors qu'on a choisi son k en regardant ces mêmes scores (donc son résultat est même un peu trop flatteur). On garde la régression linéaire, qui prévoit mieux et qui en plus s'explique facilement.

Le modèle retenu donne : billets = 39,4 x notoriété + 0,22 x capacité - 10,9 x prix + 952 si c'est un samedi + 2 205. Concrètement :

- 10 points de notoriété en plus, c'est environ 394 billets de plus ;
- 1 000 places de plus dans la configuration, c'est 219 billets de plus ;
- 10 € de plus sur le prix moyen, c'est 109 billets de moins ;
- un samedi, c'est 952 billets de plus.

Avant de faire confiance au modèle, on a vérifié plusieurs choses. Les résidus calculés sur des soirées non vues n'ont pas de forme ni d'entonnoir, donc l'erreur ne grossit pas pour les grosses soirées (`figures/q3_prevu_reel_residus.png`). Les trois prix bloqués à 18 € ne changent rien : sans eux, +10 € donnent toujours -109 billets. Et comme on ne peut pas vendre plus que la capacité, les prévisions sont bloquées au nombre de places.

Pour la marge d'erreur, on a pris toutes les erreurs faites sur des soirées non vues et on a regardé entre quelles valeurs se trouvent 80 % d'entre elles : de -1 100 à +1 180 billets autour de la prévision. On a vérifié que cette fourchette contient bien 80 % des soirées (entre 76 et 83 % selon le découpage).

| Prévision (prix moyen 72 €) [fourchette à 80 %] | 6 500 places | 9 800 places | 15 800 places |
|---|---|---|---|
| notoriété 15, en semaine | 3 430 [2 330 - 4 610] | 4 160 [3 060 - 5 340] | 5 470 [4 370 - 6 650] |
| notoriété 35, en semaine | 4 220 [3 120 - 5 400] | 4 950 [3 850 - 6 120] | 6 260 [5 160 - 7 440] |
| notoriété 60, un samedi | 6 160 [5 060 - 6 500] | 6 880 [5 780 - 8 060] | 8 200 [7 100 - 9 380] |
| notoriété 90, un samedi | 6 500 (complet) | 8 060 [6 960 - 9 240] | 9 380 [8 280 - 10 560] |

Avec ce modèle, on se trompe en moyenne de 750 billets, contre 1 390 si on annonce simplement la moyenne de la saison : l'erreur est presque divisée par deux.

Ce qu'on conseille au Dôme, c'est d'annoncer deux chiffres au producteur : la prévision du modèle, et le bas de la fourchette comme engagement, puisque 9 soirées sur 10 vendent au moins ce chiffre. Il faudra aussi vérifier avec le Dôme quelle colonne du jour est la bonne : c'est le samedi de `jour_semaine` qui améliore la prévision, pas celui calculé depuis la date, donc c'est plutôt la date qui semble fausse.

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

## Question 8 : quel levier pour chaque public, et lequel fait vivre la billetterie ?

La direction me demande deux choses : quelle action mener avec chacun des quatre publics trouvés en Q7 (abonnement, offre famille, avant-première ou rien), et quel public fait vraiment vivre la billetterie. Le code est dans `src/q8_leviers.py` ; il réutilise le public de chaque spectateur que la Q7 enregistre dans `data/propre/publics_q7.csv`, donc il faut lancer la Q7 avant.

Plutôt que de choisir un levier au feeling, j'ai d'abord voulu comprendre ce qui fait revenir un spectateur, puisque trois des quatre leviers servent justement à faire revenir les gens. J'ai donc procédé par découverte : regarder les données, essayer plusieurs algorithmes, et ne garder que ce qui tient.

**Le poids de chaque public.** Le fichier des billets n'est qu'un échantillon (environ 7 billets par soirée), donc je compare des parts et jamais des montants totaux. En plus des parts de spectateurs et de chiffre d'affaires, j'ai calculé « l'argent qui ne revient pas » : ce que dépensent (billet + bar) les spectateurs qui ne reviennent pas la saison suivante. C'est exactement ce qu'un levier de fidélisation peut aller rechercher.

| Public | Part des spectateurs | Part du CA billetterie | Part de l'argent qui ne revient pas | Reviennent |
|---|---|---|---|---|
| Habitués | 34 % | 34 % | 17 % | 80 % |
| Nouveaux venus | 43 % | 45 % | **62 %** | 43 % |
| Anticipateurs | 16 % | 15 % | 15 % | 57 % |
| Loges premium | 7 % | 7 % | 5 % | 73 % |

Les Nouveaux venus font vivre la billetterie (45 % du chiffre d'affaires) mais ils représentent à eux seuls 62 % de l'argent qui part chaque année. Les Loges premium pèsent 28 % du chiffre d'affaires du bar pour 7 % du public, mais le nettoyage a montré que la dépense au bar en loge n'est pas mesurée comme ailleurs (jamais sous 18 €, sans doute un forfait) : je ne m'appuie donc pas sur ce chiffre pour décider.

**Ce qui fait revenir un spectateur.** J'ai d'abord regardé le taux de retour selon chaque information, une par une. Le fait d'être déjà venu écrase tout : 80 % des déjà venus reviennent contre 44 % des autres, soit 36 points d'écart. L'âge, la zone, le genre et le jour font bouger le taux de 13 à 16 points, et le délai d'achat de 5 points seulement.

Pour vérifier si un algorithme trouvait mieux en combinant tout, j'ai essayé de prédire « revient la saison suivante » avec plusieurs méthodes vues en cours. Je les ai comparées avec l'AUC en validation croisée (5 paquets, répétée 5 fois) : 0,5 veut dire pas mieux que le hasard, 1 veut dire parfait. La validation croisée est importante ici, parce qu'un modèle jugé sur les spectateurs qu'il a appris aurait l'air bien meilleur qu'il ne l'est.

| Méthode | AUC |
|---|---|
| Déjà venu seul | 0,68 |
| Public de la Q7 seul | 0,69 |
| **Déjà venu + âge (régression logistique)** | **0,71** |
| Régression logistique avec toutes les infos | 0,70 |
| Forêt aléatoire avec toutes les infos | 0,70 |
| Arbre de décision à 3 niveaux | 0,68 |
| Arbre de décision à 6 niveaux | 0,67 |

Tous les modèles tournent autour de 0,7 et leurs marges d'erreur se recouvrent. Ajouter toutes les informations ne fait gagner que 2 points par rapport à « déjà venu » seul, et l'arbre à 6 niveaux fait moins bien que celui à 3 : il apprend le hasard de l'échantillon. J'ai donc gardé le modèle le plus simple, « déjà venu + âge », qui fait aussi bien que la forêt aléatoire et qui s'explique en une phrase :

| | Moins de 45 ans | 45 ans et plus |
|---|---|---|
| Déjà venu | 82 % reviennent | 73 % reviennent |
| Jamais venu | 47 % reviennent | **32 % reviennent** |

Le public le plus fragile est donc celui qui vient pour la première fois, surtout après 45 ans.

**Mon levier pour chaque public.** Les données ne contiennent aucune campagne passée, donc je ne peux pas mesurer l'effet d'un levier. Je chiffre un scénario : le levier fait gagner 10 points de taux de retour dans le public visé, projeté sur 10 000 spectateurs.

| Public | Levier | Pourquoi | Ce que ça rapporte (+10 points, pour 10 000 spectateurs) |
|---|---|---|---|
| **Nouveaux venus** | **Offre de retour** (réduction sur un 2e spectacle, envoyée après la première venue), à pousser en priorité chez les 45 ans et plus | 62 % de l'argent qui ne revient pas, et c'est là que le taux de retour a le plus de marge (43 %) | ≈ 430 spectateurs et ≈ 33 600 € |
| **Habitués** | **Abonnement** | Ils reviennent déjà à 80 % : l'abonnement sécurise ce chiffre d'affaires à l'avance plutôt que de payer un retour déjà acquis | Le calcul donne ≈ 340 spectateurs, mais passer de 80 à 90 % est bien plus dur que de 43 à 53 % |
| **Anticipateurs** | **Avant-première / prévente** | Ils achètent 3 mois avant : leur ouvrir la vente en premier les récompense et lance les ventes tôt | ≈ 160 spectateurs et ≈ 11 100 € |
| **Loges premium** | **Rien** sur le prix | Déjà fidèles (73 %) et ce sont eux qui dépensent le plus (92 € en moyenne) : une remise coûterait plus qu'elle ne rapporterait | — |

Je ne recommande pas l'offre famille : rien dans les données ne permet de repérer une famille (pas de nombre de billets par commande, et l'âge 12 était une valeur par défaut). C'est une information que le Dôme devrait commencer à collecter.

**Ma recommandation.** Le chiffre : les Nouveaux venus apportent 45 % de la billetterie mais 62 % de l'argent qui ne revient pas, et seulement 43 % reviennent. La décision : mettre l'effort de fidélisation sur eux, avec une offre de retour envoyée après leur première venue, en commençant par les 45 ans et plus (32 % de retour seulement). Ce que ça rapporte : chaque gain de 10 points de retour sur ce public vaut environ 430 spectateurs et 33 600 € pour 10 000 spectateurs. Comme ce gain reste une hypothèse, je conseille de tester l'offre sur une partie des nouveaux venus et de comparer avec ceux qui ne la reçoivent pas avant de la généraliser.
