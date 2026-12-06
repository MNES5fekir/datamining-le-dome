# Question 1 sur le remplissage de la salle
# Pour la programmation tout depend de la vedette
# Pour les equipes de salle tout depend du jour
# On suit les etapes vues en cours
# On regarde les donnees puis on compare des regressions
# Chaque modele est juge en validation croisee

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from nettoyage import charger_evenements, controle_jour_date


# ETAPE 1 charger et regarder

df = charger_evenements()
controle_jour_date(df)

# On garde les soirees avec un remplissage et une notoriete connus
df = df.dropna(subset=["billets_vendus", "notoriete_artiste"]).copy()
print(df.shape)
print(df["taux_remplissage"].describe())

# Lecture
# Il reste 92 soirees
# La salle est remplie a 58 pour cent en moyenne


# ETAPE 2 le remplissage moyen par groupe

df["tranche_notoriete"] = pd.cut(df["notoriete_artiste"], [0, 20, 40, 60, 80, 101],
                                 right=False, labels=["0-20", "20-40", "40-60", "60-80", "80-100"])

par_notoriete = df.groupby("tranche_notoriete", observed=True)["taux_remplissage"].mean()
par_jour = df.groupby("jour_semaine")["taux_remplissage"].mean()
par_jour = par_jour.reindex(["mar", "mer", "jeu", "ven", "sam", "dim"])
par_capacite = df.groupby("capacite")["taux_remplissage"].mean()
par_genre = df.groupby("genre")["taux_remplissage"].mean()

print(par_notoriete.round(3))
print(par_jour.round(3))
print(par_capacite.round(3))
print(par_genre.round(3))
print(df.groupby("jour_semaine").size())

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
axes[0].bar(par_notoriete.index.astype(str), par_notoriete.values)
axes[0].set_title("Remplissage selon la notoriete")
axes[0].set_ylabel("taux de remplissage moyen")
axes[1].bar(par_jour.index, par_jour.values)
axes[1].set_title("Remplissage selon le jour")
axes[2].bar(par_capacite.index.astype(str), par_capacite.values)
axes[2].set_title("Remplissage selon la capacite")
plt.tight_layout()
plt.savefig("figures/q1_remplissage_par_groupe.png", dpi=150)

# Lecture
# Le remplissage passe de 45 a 77 pour cent avec la notoriete
# Il passe de 75 a 45 pour cent quand la salle grandit
# Le samedi est a 66 pour cent
# Les autres jours sont entre 47 et 59 pour cent


# ETAPE 3 la correlation

colonnes = ["notoriete_artiste", "capacite", "prix_moyen_eur", "taux_remplissage"]
print(df[colonnes].corr().round(2))

# Lecture
# La notoriete est liee au remplissage
# La capacite aussi mais dans l autre sens
# La correlation regarde une seule variable a la fois
# Il faut donc une regression avec plusieurs variables


# ETAPE 4 le modele de reference la moyenne

y = df["taux_remplissage"]
y_moyenne = [y.mean()] * len(y)
rmse_moyenne = mean_squared_error(y, y_moyenne) ** 0.5
print("RMSE du modele moyenne", round(rmse_moyenne, 4))

# Lecture
# C est l erreur a battre


# ETAPE 5 la regression avec plusieurs variables

X = df[["notoriete_artiste", "capacite", "prix_moyen_eur"]]
modele = LinearRegression()
modele.fit(X, y)
print(modele.coef_, modele.intercept_)

y_pred = modele.predict(X)
rmse = mean_squared_error(y, y_pred) ** 0.5
print("RMSE", round(rmse, 4), "R2", round(r2_score(y, y_pred), 3))

# Lecture
# Le modele fait mieux que la moyenne
# Mais ce score est mesure sur les donnees d apprentissage


# ETAPE 6 apprendre ici mesurer la

# Avec 92 soirees un seul decoupage depend trop du hasard
# On utilise donc la validation croisee en 5 paquets
cv = KFold(5, shuffle=True, random_state=42)

# Le genre et le jour sont du texte
# On les change en colonnes de 0 et de 1
# On retire une colonne de reference pour eviter un doublon
jours = pd.get_dummies(df["jour_semaine"], prefix="jour", drop_first=True, dtype=int)
jours_date = pd.get_dummies(df["jour_date"], prefix="date", drop_first=True, dtype=int)
genres = pd.get_dummies(df["genre"], prefix="genre", drop_first=True, dtype=int)

# Six colonnes pour le jour font beaucoup pour 92 lignes
# Les jours inutiles peuvent cacher un jour utile
# On teste donc aussi samedi ou pas samedi
df["samedi"] = (df["jour_semaine"] == "sam").astype(int)
df["samedi_date"] = (df["jour_date"] == "sam").astype(int)

base = df[["notoriete_artiste", "capacite", "prix_moyen_eur"]]

modeles = [
    ["notoriete seule", df[["notoriete_artiste"]]],
    ["capacite seule", df[["capacite"]]],
    ["jour seul", jours],
    ["jour seul depuis la date", jours_date],
    ["genre seul", genres],
    ["prix seul", df[["prix_moyen_eur"]]],
    ["notoriete et capacite", df[["notoriete_artiste", "capacite"]]],
    ["notoriete capacite prix", base],
    ["avec le genre", pd.concat([base, genres], axis=1)],
    ["avec le genre et le jour", pd.concat([base, genres, jours], axis=1)],
    ["avec le samedi", pd.concat([base, df[["samedi"]]], axis=1)],
    ["avec le samedi depuis la date", pd.concat([base, df[["samedi_date"]]], axis=1)],
]

noms = []
r2_moyens = []
for nom, X in modeles:
    scores = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
    print(nom, round(scores.mean(), 3), round(scores.std(), 3))
    noms.append(nom)
    r2_moyens.append(scores.mean())

plt.figure(figsize=(8, 4.5))
plt.barh(noms, [max(r, 0) for r in r2_moyens])
plt.gca().invert_yaxis()
plt.xlabel("R2 en validation croisee")
plt.title("Part du remplissage expliquee sur des soirees non vues")
plt.tight_layout()
plt.savefig("figures/q1_r2_par_modele.png", dpi=150)

# Lecture
# Un R2 negatif veut dire que le modele fait pire que la moyenne
# Le jour seul et le genre seul ne servent a rien
# Notoriete et capacite donnent environ 0 virgule 55
# Les six jours ensemble n ajoutent rien
# Le samedi seul fait monter le score a 0 virgule 62
# Le samedi tire de la date ne fait presque rien


# ETAPE 7 le modele retenu

X = df[["notoriete_artiste", "capacite", "prix_moyen_eur", "samedi"]]
modele = LinearRegression()
modele.fit(X, y)
print(modele.coef_, modele.intercept_)

# On refait le meme modele en nombre de billets
# La direction comprend mieux les billets
modele_billets = LinearRegression()
modele_billets.fit(X, df["billets_vendus"])
print(modele_billets.coef_, modele_billets.intercept_)

# On verifie si les vedettes du samedi sont plus connues
# Si oui le samedi ne serait pas la vraie cause
print(df.groupby("samedi")[["notoriete_artiste", "capacite", "prix_moyen_eur"]].mean().round(1))

# On regarde les residus du modele
# Ils ne doivent pas avoir de forme
y_pred = modele.predict(X)
residus = y - y_pred
plt.figure(figsize=(6, 4))
plt.scatter(y_pred, residus)
plt.axhline(0, color="grey", linestyle="--")
plt.xlabel("remplissage predit")
plt.ylabel("residu")
plt.title("Residus du modele retenu")
plt.tight_layout()
plt.savefig("figures/q1_residus.png", dpi=150)

# Lecture
# Dix points de notoriete donnent environ 4 points de remplissage
# Mille places de plus enlevent environ 3 points de remplissage
# Un samedi ajoute environ 10 points soit environ 950 billets
# Les vedettes du samedi ne sont pas plus connues que les autres
# Les residus n ont pas de forme particuliere


# ETAPE 8 la decision

# On predit chaque taille de salle avec et sans samedi
# Le prix est fixe a la mediane
prix_median = df["prix_moyen_eur"].median()
lignes = []
for notoriete in [10, 30, 50, 70, 90]:
    for capacite in [6500, 9800, 15800]:
        for samedi in [0, 1]:
            nouveau = pd.DataFrame([[notoriete, capacite, prix_median, samedi]], columns=X.columns)
            taux = min(modele.predict(nouveau)[0], 1)  # Une salle ne peut pas depasser cent pour cent
            lignes.append([notoriete, capacite, samedi, round(taux, 2), round(taux * capacite)])

prevision = pd.DataFrame(lignes, columns=["notoriete", "capacite", "samedi", "taux_prevu", "billets_prevus"])
print(prevision.to_string(index=False))

# Reponse
# Le remplissage depend d abord de la vedette et de la taille de salle
# Le samedi ajoute environ 950 billets
# Les autres jours ne changent rien
# Pour une vedette peu connue en semaine la salle de 9800 places suffit
# Il vaut mieux garder les samedis pour les grandes salles
