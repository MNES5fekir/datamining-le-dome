# Question 2 sur une hausse du prix de dix pour cent
# On veut savoir si les ventes restent les memes
# On suit les etapes vues en cours
# On reprend le modele de la question 1 et on lit le coefficient du prix
# On verifie ensuite que ce coefficient est stable
# Pour finir on simule la hausse sur toute la saison

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from nettoyage import charger_evenements, charger_billets


# ETAPE 1 charger et regarder

df = charger_evenements(verbose=False)
df = df.dropna(subset=["billets_vendus", "notoriete_artiste"]).copy()
df["samedi"] = (df["jour_semaine"] == "sam").astype(int)
print(df.shape)
print(df["prix_moyen_eur"].describe().round(1))

# Lecture
# On garde les 92 soirees de la question 1
# Le prix moyen va de 18 a 137 euros


# ETAPE 2 le prix tout seul

print(df["prix_moyen_eur"].corr(df["billets_vendus"]).round(2))
print(df[["notoriete_artiste", "capacite", "samedi", "prix_moyen_eur"]].corr().round(2))

# Lecture
# Le prix seul est un peu lie aux ventes
# Mais une vedette connue peut etre chere et remplir quand meme
# Il faut donc lire le prix avec les autres variables
# Le prix est peu lie a la notoriete donc le melange reste limite


# ETAPE 3 le prix dans la regression avec plusieurs variables

y = df["billets_vendus"]
X_sans_prix = df[["notoriete_artiste", "capacite", "samedi"]]
X = df[["notoriete_artiste", "capacite", "samedi", "prix_moyen_eur"]]

modele = LinearRegression()
modele.fit(X, y)
print(modele.coef_, modele.intercept_)
coef_prix = modele.coef_[3]
print("coefficient du prix", round(coef_prix, 1))

# On regarde si le prix aide a prevoir des soirees jamais vues
cv = KFold(5, shuffle=True, random_state=42)
scores_sans_prix = cross_val_score(LinearRegression(), X_sans_prix, y, cv=cv, scoring="r2")
scores_avec_prix = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
print("sans le prix", round(scores_sans_prix.mean(), 3), round(scores_sans_prix.std(), 3))
print("avec le prix", round(scores_avec_prix.mean(), 3), round(scores_avec_prix.std(), 3))

# Lecture
# Un euro de plus fait perdre environ 11 billets par soiree
# Le prix ameliore un peu la prevision sur des soirees non vues


# ETAPE 4 le coefficient est il stable

# On refait le modele sur chaque paquet d apprentissage
# Vingt decoupages de cinq paquets donnent cent modeles
coefs = []
for graine in range(20):
    kf = KFold(5, shuffle=True, random_state=graine)
    for idx_train, idx_test in kf.split(X):
        m = LinearRegression()
        m.fit(X.iloc[idx_train], y.iloc[idx_train])
        coefs.append(m.coef_[3])
coefs = pd.Series(coefs)
print(coefs.describe().round(1))
print("toujours negatif", (coefs < 0).all())

# On refait le modele sans les trois prix bloques vers 18 euros
plancher = df["evenement_id"].isin(["EV316", "EV320", "EV329"])
m = LinearRegression()
m.fit(X[~plancher], y[~plancher])
print("sans les prix bloques", round(m.coef_[3], 1))

# On refait le modele avec le genre en plus
# Le sport coute beaucoup moins cher que le reste
genres = pd.get_dummies(df["genre"], prefix="genre", drop_first=True, dtype=int)
X_genre = pd.concat([X, genres], axis=1)
m = LinearRegression()
m.fit(X_genre, y)
print("avec le genre", round(m.coef_[3], 1))

plt.figure(figsize=(6, 4))
plt.hist(coefs, bins=20)
plt.axvline(0, color="red", linestyle="--", label="aucun effet")
plt.axvline(coef_prix, color="black", label="modele complet")
plt.xlabel("billets perdus par euro de hausse")
plt.ylabel("nombre de modeles")
plt.title("Coefficient du prix sur 100 sous echantillons")
plt.legend()
plt.tight_layout()
plt.savefig("figures/q2_stabilite_coef_prix.png", dpi=150)

# Lecture
# Le coefficient va de moins 16 a moins 7
# Il reste toujours negatif
# Sans les prix bloques et avec le genre il ne bouge presque pas


# ETAPE 5 simuler une hausse de dix pour cent

X_hausse = X.copy()
X_hausse["prix_moyen_eur"] = X["prix_moyen_eur"] * 1.10

# Quatre soirees depasseraient le prix le plus haut du fichier
# Pour elles le modele va au dela des donnees
print("hors du domaine", (X_hausse["prix_moyen_eur"] > X["prix_moyen_eur"].max()).sum())

billets_avant = modele.predict(X)
billets_apres = modele.predict(X_hausse)
perte = billets_avant.sum() - billets_apres.sum()
print("billets perdus sur la saison", round(perte))
print("en pourcentage", round(-perte / billets_avant.sum() * 100, 2))
print("par soiree", round(perte / len(df)))

ca_avant = (billets_avant * X["prix_moyen_eur"]).sum()
ca_apres = (billets_apres * X_hausse["prix_moyen_eur"]).sum()
print("chiffre d affaires en pourcentage", round((ca_apres / ca_avant - 1) * 100, 2))

# On calcule une fourchette avec le coefficient le plus faible et le plus fort
hausse_euros = (X_hausse["prix_moyen_eur"] - X["prix_moyen_eur"]).sum()
for c in [coefs.min(), coefs.max()]:
    p = -c * hausse_euros
    print("coefficient", round(c, 1), "billets perdus", round(p), "pourcentage", round(-p / billets_avant.sum() * 100, 2))

# On calcule ce que le bar perd avec moins de spectateurs
# Les loges ont un forfait donc on les laisse de cote
billets = charger_billets(verbose=False)
conso_moyenne = billets.loc[billets["zone"] != "loge", "conso_bar_eur"].mean()
print("conso moyenne hors loge", round(conso_moyenne, 2), "perte bar", round(perte * conso_moyenne))

# Lecture
# On perdrait environ 7150 billets soit environ 1 pour cent
# La recette billetterie monterait d environ 8 pour cent
# Le bar perdrait environ 40000 euros


# ETAPE 6 la perte selon le prix de depart

df["billets_perdus"] = billets_avant - billets_apres
df["tranche_prix"] = pd.cut(df["prix_moyen_eur"], [0, 50, 75, 100, 140],
                            labels=["moins de 50", "50 a 75", "75 a 100", "plus de 100"])
perte_par_tranche = df.groupby("tranche_prix", observed=True)["billets_perdus"].mean()
print(perte_par_tranche.round(0))
print(df.groupby("tranche_prix", observed=True).size())

plt.figure(figsize=(6, 4))
plt.bar(perte_par_tranche.index.astype(str), perte_par_tranche.values)
plt.xlabel("prix moyen actuel en euros")
plt.ylabel("billets perdus par soiree")
plt.title("Effet prevu d une hausse de 10 pour cent du prix")
plt.tight_layout()
plt.savefig("figures/q2_billets_perdus_par_tranche.png", dpi=150)

# Reponse
# La phrase est fausse au sens strict car on perd des billets
# Mais la perte est petite et la recette monte
# Il faut faire la hausse en entier sous 75 euros
# Il faut une hausse plus petite au dessus de 100 euros
# Il faut tester sur quelques soirees avant toute la saison
