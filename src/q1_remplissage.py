# Question 1 sur le remplissage de la salle
# Pour la programmation tout depend de la vedette
# Pour les equipes de salle tout depend du jour
# On regarde en premier le taux moyen par groupe
# Ensuite on fait une regression avec plusieurs variables
# On juge chaque modele sur des soirees jamais vues
# Pour cela on utilise la validation croisee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from nettoyage import charger_evenements, controle_jour_date

ev = charger_evenements()
controle_jour_date(ev)

# On garde les soirees avec un remplissage connu
# On garde aussi celles avec une notoriete connue
ev = ev.dropna(subset=["billets_vendus", "notoriete_artiste"]).copy()
print("Événements utilisés pour la question 1 :", len(ev))
print(f"Remplissage moyen : {ev['taux_remplissage'].mean():.1%}")

# Partie 1
# On calcule le taux moyen par groupe
ev["tranche_notoriete"] = pd.cut(ev["notoriete_artiste"], [0, 20, 40, 60, 80, 101],
                                 right=False, labels=["0-20", "20-40", "40-60", "60-80", "80-100"])
ordre_jours = ["mar", "mer", "jeu", "ven", "sam", "dim"]

tableaux = {
    "notoriété": ev.groupby("tranche_notoriete", observed=True)["taux_remplissage"].agg(["mean", "count"]),
    "jour (colonne jour_semaine)": ev.groupby("jour_semaine")["taux_remplissage"].agg(["mean", "count"]).reindex(ordre_jours),
    "capacité": ev.groupby("capacite")["taux_remplissage"].agg(["mean", "count"]),
    "genre": ev.groupby("genre")["taux_remplissage"].agg(["mean", "count"]),
}
for nom, t in tableaux.items():
    print("\nRemplissage moyen par", nom)
    print(t.round(3))

# On mesure la difference entre le meilleur et le pire groupe
for nom, t in tableaux.items():
    print(f"Écart max-min selon {nom:28s}: {t['mean'].max() - t['mean'].min():.1%}")

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, (nom, t) in zip(axes, list(tableaux.items())[:3]):
    ax.bar(t.index.astype(str), t["mean"], color="steelblue")
    ax.set_title("Remplissage selon " + nom)
    for i, (m, n) in enumerate(zip(t["mean"], t["count"])):
        ax.text(i, m + 0.01, f"{m:.0%}\nn={n}", ha="center", fontsize=8)
axes[0].set_ylabel("taux de remplissage moyen")
axes[0].set_ylim(0, 0.95)
plt.tight_layout()
plt.savefig("figures/q1_remplissage_par_groupe.png", dpi=150)

# Partie 2
# On fait une regression avec plusieurs variables
# Le genre et le jour sont du texte
# On les change en colonnes de 0 et de 1
# On retire une colonne de reference pour eviter un doublon
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Six colonnes pour le jour font beaucoup pour 92 lignes
# Les jours inutiles peuvent cacher un jour utile
# On teste donc juste samedi ou pas samedi
# On le fait avec le jour saisi et avec le jour de la date
ev["samedi"] = (ev["jour_semaine"] == "sam").astype(int)
ev["samedi_date"] = (ev["jour_date"] == "sam").astype(int)


def r2_validation_croisee(colonnes):
    X = pd.get_dummies(ev[colonnes], drop_first=True, dtype=int)
    y = ev["taux_remplissage"]
    scores = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2")
    return scores.mean(), scores.std()


modeles = {
    "notoriété seule": ["notoriete_artiste"],
    "capacité seule": ["capacite"],
    "jour seul (jour_semaine)": ["jour_semaine"],
    "jour seul (calculé depuis date)": ["jour_date"],
    "genre seul": ["genre"],
    "prix seul": ["prix_moyen_eur"],
    "notoriété + capacité": ["notoriete_artiste", "capacite"],
    "notoriété + capacité + prix": ["notoriete_artiste", "capacite", "prix_moyen_eur"],
    "+ genre": ["notoriete_artiste", "capacite", "prix_moyen_eur", "genre"],
    "+ genre + jour": ["notoriete_artiste", "capacite", "prix_moyen_eur", "genre", "jour_semaine"],
    "+ samedi (jour_semaine)": ["notoriete_artiste", "capacite", "prix_moyen_eur", "samedi"],
    "+ samedi (calculé depuis date)": ["notoriete_artiste", "capacite", "prix_moyen_eur", "samedi_date"],
}
print("\nR² en validation croisée (5 paquets) : moyenne ± écart-type")
resultats = {}
for nom, cols in modeles.items():
    moy, et = r2_validation_croisee(cols)
    resultats[nom] = moy
    print(f"  {nom:35s} {moy:6.3f} ± {et:.3f}")

# Un score negatif veut dire que le modele fait pire que la moyenne
# Dans ce cas la variable ne sert a rien

plt.figure(figsize=(8, 4.5))
noms = list(resultats.keys())
valeurs = [max(v, 0) for v in resultats.values()]  # Un score negatif est affiche a zero
plt.barh(noms, valeurs, color=["darkorange" if ("jour" in n or "samedi" in n) else "steelblue" for n in noms])
plt.gca().invert_yaxis()
plt.xlabel("R² en validation croisée (valeurs négatives ramenées à 0)")
plt.title("Part du remplissage expliquée, sur des événements non vus")
plt.tight_layout()
plt.savefig("figures/q1_r2_par_modele.png", dpi=150)

# Partie 3
# On garde le modele avec notoriete capacite prix et samedi
colonnes = ["notoriete_artiste", "capacite", "prix_moyen_eur", "samedi"]
modele = LinearRegression().fit(ev[colonnes], ev["taux_remplissage"])
coef = dict(zip(colonnes, modele.coef_))
print("\nModèle retenu : taux = "
      f"{coef['notoriete_artiste']:.5f} x notoriété "
      f"{coef['capacite']:+.6f} x capacité "
      f"{coef['prix_moyen_eur']:+.5f} x prix "
      f"{coef['samedi']:+.3f} x samedi {modele.intercept_:+.3f}")
print(f"  +10 points de notoriété   -> {1000 * coef['notoriete_artiste']:+.1f} points de remplissage")
print(f"  +1 000 places de capacité -> {100000 * coef['capacite']:+.1f} points de remplissage")
print(f"  un samedi                 -> {100 * coef['samedi']:+.1f} points de remplissage")

# On refait le meme modele en nombre de billets
# La direction comprend mieux les billets
modele_billets = LinearRegression().fit(ev[colonnes], ev["billets_vendus"])
print(f"  un samedi                 -> {modele_billets.coef_[3]:+.0f} billets")

# On verifie si les vedettes du samedi sont plus connues
# Si oui le samedi ne serait pas la vraie cause
print("\nComparaison samedi / autres jours")
print(ev.groupby("samedi")[["notoriete_artiste", "capacite", "prix_moyen_eur"]].mean().round(1))

# On regarde les residus du modele
# Ils ne doivent pas avoir de forme
predit = modele.predict(ev[colonnes])
residus = ev["taux_remplissage"] - predit
plt.figure(figsize=(6, 4))
plt.scatter(predit, residus, alpha=0.7)
plt.axhline(0, color="grey", linestyle="--")
plt.xlabel("remplissage prédit")
plt.ylabel("résidu (réel - prédit)")
plt.title("Résidus du modèle retenu")
plt.tight_layout()
plt.savefig("figures/q1_residus.png", dpi=150)

# Partie 4
# On choisit la taille de salle selon la notoriete
# On regarde aussi a qui donner les samedis
prix_median = ev["prix_moyen_eur"].median()
print(f"\nPrévision par configuration (prix fixé à la médiane, {prix_median:.0f} €)")
lignes = []
for notoriete in [10, 30, 50, 70, 90]:
    for capacite in [6500, 9800, 15800]:
        for samedi in [0, 1]:
            x = pd.DataFrame([[notoriete, capacite, prix_median, samedi]], columns=colonnes)
            taux = min(modele.predict(x)[0], 1)  # Une salle ne peut pas depasser cent pour cent
            lignes.append([notoriete, capacite, samedi, taux, taux * capacite])
config = pd.DataFrame(lignes, columns=["notoriete", "capacite", "samedi", "taux_prevu", "billets_prevus"])
print(config.round({"taux_prevu": 2, "billets_prevus": 0}).to_string(index=False))
