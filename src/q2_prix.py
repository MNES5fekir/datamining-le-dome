# Question 2 sur une hausse du prix de dix pour cent
# On veut savoir si les ventes restent les memes
# On reprend le modele de la question 1
# On regarde le prix avec les autres variables
# Le prix seul peut tromper
# Une vedette connue peut etre chere et remplir quand meme
# On verifie ensuite que le resultat est stable
# Pour finir on simule la hausse sur toute la saison
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from nettoyage import charger_evenements

ev = charger_evenements(verbose=False)
ev = ev.dropna(subset=["billets_vendus", "notoriete_artiste"]).copy()
ev["samedi"] = (ev["jour_semaine"] == "sam").astype(int)
print("Événements utilisés :", len(ev))
print(f"Prix moyen : de {ev['prix_moyen_eur'].min():.0f} € à {ev['prix_moyen_eur'].max():.0f} €"
      f" (médiane {ev['prix_moyen_eur'].median():.0f} €)")

# Ces trois soirees ont un prix bloque vers 18 euros
plancher = ev["evenement_id"].isin(["EV316", "EV320", "EV329"])

colonnes = ["notoriete_artiste", "capacite", "samedi", "prix_moyen_eur"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Partie 0
# On regarde le prix tout seul
corr = ev["prix_moyen_eur"].corr(ev["billets_vendus"])
print(f"\nCorrélation prix / billets vendus (prix seul) : {corr:.2f}")
print("Corrélation du prix avec les autres variables :")
print(ev[["notoriete_artiste", "capacite", "samedi"]].corrwith(ev["prix_moyen_eur"]).round(2))

# Partie 1
# On met le prix dans le modele avec les autres variables
modele = LinearRegression().fit(ev[colonnes], ev["billets_vendus"])
coef_prix = modele.coef_[colonnes.index("prix_moyen_eur")]
print(f"\nModèle billets ~ notoriété + capacité + samedi + prix")
print(f"  coefficient du prix : {coef_prix:.1f} billets par euro en plus")

# On regarde si le prix aide a prevoir des soirees jamais vues
sans_prix = cross_val_score(LinearRegression(), ev[colonnes[:-1]], ev["billets_vendus"], cv=cv, scoring="r2")
avec_prix = cross_val_score(LinearRegression(), ev[colonnes], ev["billets_vendus"], cv=cv, scoring="r2")
print(f"  R² validation croisée sans le prix : {sans_prix.mean():.3f}")
print(f"  R² validation croisée avec le prix : {avec_prix.mean():.3f}")

# Partie 2
# On verifie que le coefficient du prix est stable
# On refait le modele sur chaque paquet de la validation croisee
# On regarde si le coefficient change beaucoup
# On regarde aussi si son signe change
coefs = []
for graine in range(20):  # Vingt decoupages donnent cent modeles
    kf = KFold(n_splits=5, shuffle=True, random_state=graine)
    for idx_train, _ in kf.split(ev):
        m = LinearRegression().fit(ev[colonnes].iloc[idx_train], ev["billets_vendus"].iloc[idx_train])
        coefs.append(m.coef_[colonnes.index("prix_moyen_eur")])
coefs = np.array(coefs)
print(f"\nCoefficient du prix sur 100 sous-échantillons : de {coefs.min():.1f} à {coefs.max():.1f}"
      f" (toujours négatif : {(coefs < 0).all()})")

# On refait le modele sans les trois prix bloques
m_sp = LinearRegression().fit(ev.loc[~plancher, colonnes], ev.loc[~plancher, "billets_vendus"])
print(f"Sans les 3 prix plancher : {m_sp.coef_[colonnes.index('prix_moyen_eur')]:.1f} billets par euro")

# On refait le modele avec le genre en plus
# Le sport coute beaucoup moins cher que le reste
X_genre = pd.get_dummies(ev[colonnes + ["genre"]], drop_first=True, dtype=int)
m_g = LinearRegression().fit(X_genre, ev["billets_vendus"])
print(f"Avec le genre en plus     : {m_g.coef_[list(X_genre.columns).index('prix_moyen_eur')]:.1f} billets par euro")

plt.figure(figsize=(6, 4))
plt.hist(coefs, bins=20, color="steelblue")
plt.axvline(0, color="red", linestyle="--", label="aucun effet")
plt.axvline(coef_prix, color="black", label=f"modèle complet ({coef_prix:.1f})")
plt.xlabel("billets perdus par euro de hausse (coefficient du prix)")
plt.ylabel("nombre de modèles")
plt.title("Coefficient du prix sur 100 sous-échantillons")
plt.legend()
plt.tight_layout()
plt.savefig("figures/q2_stabilite_coef_prix.png", dpi=150)

# Partie 3
# On simule une hausse de dix pour cent sur toute la saison
# Quatre soirees depasseraient le prix le plus haut du fichier
# Pour elles le modele va au dela des donnees
hausse = ev[colonnes].copy()
hausse["prix_moyen_eur"] = hausse["prix_moyen_eur"] * 1.10
hors_domaine = (hausse["prix_moyen_eur"] > ev["prix_moyen_eur"].max()).sum()
print(f"\nÉvénements qui sortiraient du domaine observé : {hors_domaine}")

billets_avant = modele.predict(ev[colonnes])
billets_apres = modele.predict(hausse)
ca_avant = (billets_avant * ev["prix_moyen_eur"]).sum()
ca_apres = (billets_apres * hausse["prix_moyen_eur"]).sum()

perte = billets_avant.sum() - billets_apres.sum()
print(f"Billets vendus sur la saison : {perte:.0f} de moins ({-perte / billets_avant.sum():+.1%})")
print(f"  soit en moyenne {perte / len(ev):.0f} billets de moins par soirée")
print(f"Chiffre d'affaires billetterie : {ca_apres / ca_avant - 1:+.1%}")

# On calcule une fourchette avec le coefficient le plus faible et le plus fort
for c in [coefs.min(), coefs.max()]:
    p = -c * (hausse["prix_moyen_eur"] - ev["prix_moyen_eur"]).sum()
    print(f"  avec un coefficient de {c:.1f} : {p:.0f} billets de moins ({-p / billets_avant.sum():+.1%})")

# On calcule ce que le bar perd avec moins de spectateurs
billets = pd.read_csv("data/Dome_billets.csv").drop_duplicates()
conso_moy = billets.loc[billets["zone"] != "loge", "conso_bar_eur"].mean()
print(f"Conso moyenne au bar hors loge : {conso_moy:.2f} € -> manque à gagner bar ≈ {perte * conso_moy:.0f} €")

# On regarde la perte selon le prix de depart
# Plus le prix est haut plus la perte est grande
ev["billets_perdus"] = billets_avant - billets_apres
ev["tranche_prix"] = pd.cut(ev["prix_moyen_eur"], [0, 50, 75, 100, 140],
                            labels=["< 50 €", "50-75 €", "75-100 €", "> 100 €"])
print("\nBillets perdus par soirée selon le prix de départ")
print(ev.groupby("tranche_prix", observed=True)["billets_perdus"].agg(["mean", "count"]).round(0))

t = ev.groupby("tranche_prix", observed=True)["billets_perdus"].mean()
plt.figure(figsize=(6, 4))
plt.bar(t.index.astype(str), t.values, color="darkorange")
plt.ylabel("billets perdus par soirée")
plt.xlabel("prix moyen actuel")
plt.title("Effet prévu d'une hausse de 10 % du prix")
plt.tight_layout()
plt.savefig("figures/q2_billets_perdus_par_tranche.png", dpi=150)
