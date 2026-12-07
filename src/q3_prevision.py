# Question 3 sur la prevision des ventes trois mois avant
# On predit un nombre de billets donc c est une regression
# On suit les etapes vues en cours
# On compare plusieurs modeles sur des soirees jamais vues
# On garde le meilleur et on donne une fourchette

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modele_ventes import evenements_modelisables, prevision_hors_echantillon, scores_par_tour
from nettoyage import charger_billets


# ETAPE 1 charger et regarder

df = evenements_modelisables()
y = df["billets_vendus"]
print(df.shape)

# On regarde si les premieres ventes sont connues trois mois avant
billets = charger_billets(verbose=False)
print("achetes 90 jours avant ou plus", round((billets["achat_jours_avant"] >= 90).mean() * 100, 1))
print("delai d achat median", billets["achat_jours_avant"].median())

# Lecture
# Seulement 8 pour cent des billets sont vendus trois mois avant
# On ne peut donc pas utiliser les premieres ventes
# On garde ce qui est connu a l annonce
# Notoriete capacite prix jour et genre
# Le taux de remplissage serait une fuite de donnees


# ETAPE 2 le choix de k pour le kNN

base = ["notoriete_artiste", "capacite", "prix_moyen_eur"]

# Le kNN calcule des distances
# On standardise sinon la capacite compte beaucoup plus que le reste
for k in [3, 5, 7, 9, 11, 15, 21]:
    knn = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))
    p = prevision_hors_echantillon(df, base + ["samedi"], knn, nb_tours=10)
    print("k", k, "MAE", round(scores_par_tour(df, p)["MAE"].mean()))

# Lecture
# k egal 5 donne la plus petite erreur
# On a choisi k avec ces scores donc son resultat est un peu trop beau


# ETAPE 3 comparer les modeles sur des soirees jamais vues

modeles = [
    ["modele moyenne", "moyenne", base, "billets"],
    ["modele de la Q1 taux fois capacite", LinearRegression(), base, "taux"],
    ["notoriete et capacite", LinearRegression(), base[:2], "billets"],
    ["notoriete capacite prix", LinearRegression(), base, "billets"],
    ["avec les 6 jours", LinearRegression(), base + ["jour_semaine"], "billets"],
    ["avec le samedi", LinearRegression(), base + ["samedi"], "billets"],
    ["avec le samedi et les genres", LinearRegression(), base + ["samedi", "genre"], "billets"],
    ["kNN k egal 5", make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)), base + ["samedi"], "billets"],
]

for nom, modele, colonnes, cible in modeles:
    s = scores_par_tour(df, prevision_hors_echantillon(df, colonnes, modele, cible))
    print(nom, "MAE", round(s["MAE"].mean()), round(s["MAE"].std()),
          "RMSE", round(s["RMSE"].mean()), "R2", round(s["R2"].mean(), 2))

# Lecture
# La moyenne se trompe de 1389 billets
# Predire les billets marche mieux que passer par le taux de la Q1
# Les 6 jours font moins bien que le samedi seul
# Les genres n aident pas en moyenne
# Le kNN fait moins bien que la regression
# On garde la regression avec le samedi qui se trompe de 746 billets


# ETAPE 4 le modele retenu

colonnes = base + ["samedi"]
X = df[colonnes]
modele = LinearRegression()
modele.fit(X, y)
print(modele.coef_, modele.intercept_)

# On refait le modele sans les trois prix bloques a 18 euros
sans_plancher = df[df["prix_moyen_eur"] > 19]
m = LinearRegression()
m.fit(sans_plancher[colonnes], sans_plancher["billets_vendus"])
print("coefficient du prix sans les prix bloques", round(m.coef_[2], 1))

# Lecture
# Dix points de notoriete donnent environ 394 billets
# Mille places de plus donnent environ 219 billets
# Dix euros de plus font perdre environ 109 billets
# Un samedi donne environ 952 billets
# Les prix bloques ne changent pas le resultat


# ETAPE 5 les residus sur des soirees jamais vues

previsions = prevision_hors_echantillon(df, colonnes, LinearRegression())
df["prevision"] = previsions.mean(axis=0)
df["residu"] = y - df["prevision"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(df["prevision"], y, alpha=0.7)
axes[0].plot([1500, 11000], [1500, 11000], "--", color="grey")
axes[0].set_xlabel("billets prevus sur une soiree non vue")
axes[0].set_ylabel("billets vendus")
axes[0].set_title("Prevu contre reel")
axes[1].scatter(df["prevision"], df["residu"], alpha=0.7)
axes[1].axhline(0, color="grey", linestyle="--")
axes[1].set_xlabel("billets prevus")
axes[1].set_ylabel("residu")
axes[1].set_title("Residus sans forme ni entonnoir")
plt.tight_layout()
plt.savefig("figures/q3_prevu_reel_residus.png", dpi=150)

# Lecture
# Les points suivent la diagonale
# Les residus n ont pas de forme
# L erreur ne grossit pas pour les grosses soirees


# ETAPE 6 la fourchette

# On prend toutes les erreurs sur des soirees jamais vues
# On garde le quantile 10 et le quantile 90
residus = pd.Series((y.values - previsions).ravel())
bas = residus.quantile(0.10)
haut = residus.quantile(0.90)
print("fourchette", round(bas), round(haut))

# On verifie que la fourchette contient bien 8 soirees sur 10
couverture = []
for p in previsions:
    dedans = ((y.values - p) >= bas) & ((y.values - p) <= haut)
    couverture.append(dedans.mean())
print("part dans la fourchette", round(np.mean(couverture), 2), round(min(couverture), 2), round(max(couverture), 2))

# Lecture
# On se trompe entre moins 1100 et plus 1180 billets pour 8 soirees sur 10
# La fourchette tient pour chaque decoupage


# ETAPE 7 la decision

# On predit quelques cas types avec un prix de 72 euros
lignes = []
for notoriete in [15, 35, 60, 90]:
    for capacite in [6500, 9800, 15800]:
        for samedi in [0, 1]:
            nouveau = pd.DataFrame([[notoriete, capacite, 72, samedi]], columns=colonnes)
            centre = min(modele.predict(nouveau)[0], capacite)
            lignes.append([notoriete, capacite, samedi, round(centre),
                           round(max(centre + bas, 0)), round(min(centre + haut, capacite))])

tableau = pd.DataFrame(lignes, columns=["notoriete", "capacite", "samedi", "prevision", "bas", "haut"])
print(tableau.to_string(index=False))

# Reponse
# Le modele se trompe de 750 billets contre 1390 avec la moyenne
# Il faut annoncer la prevision au producteur
# Il faut garder le bas de la fourchette comme engagement
