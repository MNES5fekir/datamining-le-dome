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
python src/q4_erreurs_genre.py
python src/q3_prevision.py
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

## Question 4 : la prévision se trompe-t-elle toujours pour certains genres ?

La question 3 donne un modèle qui se trompe en moyenne de 750 billets. La direction veut maintenant savoir si ces erreurs tombent au hasard, ou si le modèle se trompe toujours dans le même sens pour certains genres de spectacle. Le code est dans `src/q4_erreurs_genre.py`.

Il faut bien séparer deux choses. Se tromper beaucoup, c'est avoir une grosse erreur moyenne, mais elle peut être tantôt trop haute, tantôt trop basse. Se tromper à chaque fois, c'est avoir une erreur qui va toujours dans le même sens : c'est ce qu'on appelle un biais, et c'est ce que demande la question. On ne cherche donc pas un nouveau modèle, on regarde les résidus (vendu moins prévu) du modèle de la Q3, genre par genre. On prend les résidus calculés sur des soirées que le modèle n'a pas vues, avec les mêmes 20 validations croisées que la Q3, parce que les résidus sur les données d'apprentissage seraient trop petits.

| Genre | Soirées | Biais (billets) | Erreur moyenne | Soirées surestimées |
|---|---|---|---|---|
| rap | 13 | -469 | 595 | 85 % |
| sport | 13 | -124 | 952 | 46 % |
| rock | 23 | -88 | 777 | 52 % |
| spectacle | 8 | +73 | 676 | 25 % |
| concert pop | 26 | +248 | 704 | 38 % |
| humour | 9 | +399 | 772 | 33 % |
| tous | 92 | +10 | 746 | 48 % |

Sur toute la saison, le biais est presque nul : le modèle ne penche d'aucun côté en général. Le rap est le seul genre où il se trompe presque toujours dans le même sens : 11 soirées de rap sur 13 vendent moins que prévu, d'environ 470 billets en moyenne. Le sport, lui, a la plus grosse erreur, mais dans les deux sens : on se trompe beaucoup sur le sport, mais pas à chaque fois.

Avant de conclure, on a fait plusieurs vérifications. Le biais du rap ne dépend pas du découpage : sur les 20 validations croisées, il reste toujours entre -512 et -398 billets. On s'est aussi demandé si l'erreur venait du rap ou de la petite salle, puisque 8 des 13 soirées de rap se jouent en 6 500 places. Dans cette même salle, les autres genres vendent plutôt plus que prévu (+455 billets) alors que le rap vend moins (-704). Ce n'est donc pas la taille de salle qui fait l'erreur. Il faut quand même rester prudent : avec 13 soirées de rap, c'est un petit groupe.

Enfin on a testé une correction : ajouter au modèle une colonne « rap oui ou non » et refaire la validation croisée. L'erreur moyenne passe de 746 à 712 billets, soit un gain de 34 billets, plus grand que l'écart entre les tours (15). Ajouter les 6 genres en colonnes ne fait rien gagner : seul le rap pose problème. Comme on a choisi le rap en regardant ces mêmes résidus, ce gain est sans doute un peu trop flatteur. À artiste, salle, prix et jour égaux, une soirée de rap vend environ 610 billets de moins.

Ce qu'on conseille au Dôme, c'est de garder le modèle de la Q3 pour tous les genres sauf le rap, et de retirer environ 600 billets aux prévisions de rap (ou d'ajouter la colonne rap au modèle). Sinon, le Dôme annoncera trop de billets au producteur pour presque toutes les soirées de rap. Il faudra vérifier cette correction sur les soirées de rap de la saison prochaine.

